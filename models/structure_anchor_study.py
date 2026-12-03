"""Tune the comp-anchored structure rule on real comps (leave one out, as of each deal date).
pred = exp((sum fw_i log(metric_i) + k log(anchor)) / (sum fw_i + k)),  comps = top 3 real same-structure within 1 mile and
2 years before (ranked like the live engine), anchor = fee $/BSF x NTA multiple (shrunk with PRIOR_N / NEIGHBOR_W).
Variant 'implied': use each comp's implied multiple on the subject's fee $/BSF instead of its raw $/SF."""
import math, statistics, sys
sys.path.insert(0, ".")
from _common import open_db
db = open_db()
from lotwise import calibrate_v2 as K
from lotwise.engines import devsite, params

def med(xs): return round(statistics.median(xs), 3)
for s, grid in (("air_rights", [(3, 0.0), (3, 0.5), (12, 0.5)]), ("ground_lease", [(3, 0.5), (12, 0.5), (50, 0.5)])):
    rows = db.all("""SELECT * FROM structure_comps WHERE structure=%s AND NOT is_synthetic AND verified AND fit_weight>0
                     AND implied_multiple>0 AND coalesce(detail->>'base_quality','ok')='ok'""", (s,))
    act = {r["id"]: float(r["comp_metric_value"]) / float(r["comp_metric_sf"]) for r in rows}
    near = {r["id"]: devsite.structure_comps_near(K.subject_from_comp(r), s, str(r["deal_date"]), exclude_ids=[r["id"]], exclude_bbls=[r["bbl"]]) for r in rows}
    print(f"\n== {s} n={len(rows)} with >=1 comp: {sum(1 for v in near.values() if v)}")
    for pn, nw in grid:
        K.PRIOR_N, K.NEIGHBOR_W = pn, nw
        anchors = {}
        for r in rows:
            m, level = K.structure_multiples_from([x for x in rows if x["id"] != r["id"]], s)
            anchors[r["id"]] = float(r["engine_base_ppbsf"]) * m.get(r["nta_code"], {}).get("multiple", level)
        for variant in ("raw", "implied"):
            line = []
            for k in (0.25, 0.5, 1, 2, 4, 1e9):
                errs = []
                for r in rows:
                    a = anchors[r["id"]]
                    pts = [(float(x["fit_weight"]), math.log(float(x["comp_metric_value"]) / float(x["comp_metric_sf"]) if variant == "raw"
                                                             else float(r["engine_base_ppbsf"]) * float(x["implied_multiple"]))) for x in near[r["id"]]]
                    tw = sum(w for w, _ in pts)
                    pred = math.exp((sum(w * l for w, l in pts) + k * math.log(a)) / (tw + k)) if k < 1e8 else a
                    errs.append(abs(math.log(pred / act[r["id"]])))
                line.append(f"k={k if k < 1e8 else 'inf'}:{med(errs)}")
            print(f"  pn={pn} nw={nw} {variant:8s} " + "  ".join(line))
