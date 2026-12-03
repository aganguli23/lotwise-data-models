"""Which structure-valuation design predicts real deals best? Leave-one-out over real Manhattan comps, as of each deal date.

  A  fee $/BSF x Manhattan level
  B  fee $/BSF x NTA multiple (shrunk, PRIOR_N / NEIGHBOR_W grid)
  C  direct: fit-weighted geometric mean of nearby real same-structure comps' $/SF (radius R, 2 years before), else A
  D  blend of B and C, weight by how many nearby comps exist
Run: cd api && ../models/.venv/bin/python ../models/structure_design_study.py"""
import math
import statistics
import sys
from datetime import timedelta

sys.path.insert(0, ".")
from _common import open_db  # noqa: E402

db = open_db()
from lotwise import calibrate_v2 as K  # noqa: E402
from lotwise.engines import params  # noqa: E402
from lotwise.property_lookup import haversine_m  # noqa: E402


def med(xs):
    return round(statistics.median(xs), 3) if xs else None


def run(s):
    rows = db.all("""SELECT * FROM structure_comps WHERE structure = %s AND NOT is_synthetic AND verified AND fit_weight > 0
                       AND implied_multiple > 0 AND coalesce(detail->>'base_quality','ok') = 'ok'""", (s,))
    prior = params.PRIORS[s]
    res = {}
    actual = {r["id"]: float(r["comp_metric_value"]) / float(r["comp_metric_sf"]) for r in rows}
    base = {r["id"]: float(r["engine_base_ppbsf"]) for r in rows}

    def near(r, radius_km, years=2):
        out = []
        for x in rows:
            if x["id"] == r["id"] or x["bbl"] == r["bbl"]:
                continue
            if not (r["deal_date"] - timedelta(days=int(365.25 * years)) <= x["deal_date"] < r["deal_date"]):
                continue
            if haversine_m(r["lat"], r["lon"], x["lat"], x["lon"]) / 1000 <= radius_km:
                out.append(x)
        return out

    # A and B grid
    for pn in (3, 6, 12, 25, 50):
        for nw in (0.0, 0.25, 0.5):
            K.PRIOR_N, K.NEIGHBOR_W = pn, nw
            e_b, e_a = [], []
            for r in rows:
                m, level = K.structure_multiples_from([x for x in rows if x["id"] != r["id"]], s)
                mult = m.get(r["nta_code"], {}).get("multiple", level)
                e_b.append(abs(math.log(base[r["id"]] * mult / actual[r["id"]])))
                e_a.append(abs(math.log(base[r["id"]] * level / actual[r["id"]])))
            res[f"B nta pn={pn} nw={nw}"] = med(e_b)
            res[f"A level pn={pn}"] = med(e_a)
    K.PRIOR_N, K.NEIGHBOR_W = 3.0, 0.5
    # C and D
    for radius in (0.8, 1.609, 3.0):
        for years in (2, 4, 10):
            e_c, e_d, cover = [], [], 0
            for r in rows:
                m, level = K.structure_multiples_from([x for x in rows if x["id"] != r["id"]], s)
                a_pred = base[r["id"]] * level
                nb = near(r, radius, years)
                if nb:
                    cover += 1
                    tw = sum(float(x["fit_weight"]) for x in nb)
                    c_pred = math.exp(sum(float(x["fit_weight"]) * math.log(actual[x["id"]]) for x in nb) / tw)
                    k = len(nb) / (len(nb) + 2)
                    d_pred = math.exp(k * math.log(c_pred) + (1 - k) * math.log(a_pred))
                else:
                    c_pred = d_pred = a_pred
                e_c.append(abs(math.log(c_pred / actual[r["id"]])))
                e_d.append(abs(math.log(d_pred / actual[r["id"]])))
            res[f"C direct r={radius}km y={years}"] = (med(e_c), f"cover {cover}/{len(rows)}")
            res[f"D blend r={radius}km y={years}"] = (med(e_d), f"cover {cover}/{len(rows)}")
    # E: how noisy is the fee base itself? implied multiple spread
    ims = [math.log(float(r["implied_multiple"])) for r in rows]
    res["log implied sd"] = round(statistics.pstdev(ims), 3)
    return len(rows), res


for s in ("air_rights", "ground_lease"):
    n, res = run(s)
    print(f"\n== {s} (n={n})")
    for k, v in sorted(res.items(), key=lambda kv: (kv[1][0] if isinstance(kv[1], tuple) else kv[1]) or 9):
        print(f"  {k:32s} {v}")
