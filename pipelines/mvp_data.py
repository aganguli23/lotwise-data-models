"""MVP v1 data steps (run on the Mac, from api/):

  .venv/bin/python ../pipelines/mvp_data.py --db postgresql:///lotwise --steps geo,sales2026,structure

geo        NTA 2020 polygons (NYC Open Data 9nt8-h7nd) -> nta_adjacency for all five boroughs (shared boundary).
           Manhattan pairs from the structure-comps handoff are merged in.
sales2026  DOF rolling sales (usep-8jbt), vacant land (class V*) over $100K from 2026-01-01, through the batch1 rules:
           BBL from borough/block/lot, PLUTO zoning and lot area, zoning-table FAR -> BSF, multi-lot sales grouped by
           date + borough + price, usable = every lot's FAR resolved, outlier = land < 1,000 SF or $/BSF outside the
           borough's 1st-99th percentile. Adds NTA 2020 (point in polygon), subway distance, DOB NB filings, foot traffic.
structure  lotwise/data-structure-comps/lotwise_structure_comps_mn_bk_v5.json -> structure_comps (v5 = v4 + ACRIS Batch 3. v4: Manhattan + Brooklyn, real only;
           synthetic rows, if any, are tagged is_synthetic). Upserts on source_ref, so re-running is safe."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import httpx
import psycopg
from psycopg.types.json import Jsonb

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
COMPS_JSON = ROOT / "lotwise" / "data-structure-comps" / "lotwise_structure_comps_mn_bk_v5.json"   # v5 adds ACRIS Batch 3 (2026-12-10)
ENV = {}
for line in open(ROOT / ".env"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        ENV[k.strip()] = v.strip().strip('"').strip("'")
http = httpx.Client(timeout=120, headers={"X-App-Token": ENV.get("SOCRATA_APP_TOKEN", "")})
NYC = "https://data.cityofnewyork.us/resource"
BORO = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}


def soql(ds: str, params: dict) -> list[dict]:
    out, off = [], 0
    while True:
        p = {**params, "$limit": 5000, "$offset": off}
        rows = http.get(f"{NYC}/{ds}.json", params=p).raise_for_status().json()
        out += rows
        if len(rows) < 5000 or "$group" in params:
            return out
        off += 5000


def num(v):
    try:
        return float(str(v).replace(",", "")) if v not in (None, "") else None
    except ValueError:
        return None


def hav_m(a, b, c, d):
    p = math.pi / 180
    x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(x))


# ---------------------------------------------------------------- NTA geometry
def nta_polygons() -> dict[str, list[list[tuple[float, float]]]]:
    """nta_code -> list of rings [(lon, lat), ...] (outer rings and holes; point-in-polygon uses even-odd)."""
    rows = soql("9nt8-h7nd", {"$select": "nta2020,the_geom"})
    polys = {}
    for r in rows:
        g = r["the_geom"]
        rings = []
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            for ring in poly:
                rings.append([(float(x), float(y)) for x, y in ring])
        polys[r["nta2020"]] = rings
    return polys


def point_in(rings, lon, lat) -> bool:
    inside = False
    for ring in rings:
        j = len(ring) - 1
        for i in range(len(ring)):
            xi, yi = ring[i]
            xj, yj = ring[j]
            if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
                inside = not inside
            j = i
    return inside


def nta_for(polys, bboxes, lon, lat):
    for code, (x0, y0, x1, y1) in bboxes.items():
        if x0 <= lon <= x1 and y0 <= lat <= y1 and point_in(polys[code], lon, lat):
            return code
    return None


def bboxes_of(polys):
    out = {}
    for code, rings in polys.items():
        xs = [p[0] for r in rings for p in r]
        ys = [p[1] for r in rings for p in r]
        out[code] = (min(xs), min(ys), max(xs), max(ys))
    return out


def step_geo(cx):
    print("NTA 2020 polygons -> adjacency ...", flush=True)
    polys = nta_polygons()
    # Two NTAs are neighbors if any boundary vertices lie within ~25 m (shared edges in the city's polygons).
    cell = 0.0004                                         # ~35-45 m grid
    grid = defaultdict(set)
    for code, rings in polys.items():
        for r in rings:
            for x, y in r:
                grid[(round(x / cell), round(y / cell))].add(code)
    pairs = set()
    for (gx, gy), codes in grid.items():
        near = set(codes)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near |= grid.get((gx + dx, gy + dy), set())
        for a in codes:
            for b in near:
                if a != b:
                    pairs.add((a, b))
    hand = json.load(open(COMPS_JSON))["nta_adjacency"]
    for a, ns in hand.items():
        for b in ns:
            pairs.add((a, b))
            pairs.add((b, a))
    cx.execute("TRUNCATE nta_adjacency")
    with cx.cursor() as cur:
        cur.executemany("INSERT INTO nta_adjacency (nta_code, neighbor) VALUES (%s, %s) ON CONFLICT DO NOTHING", sorted(pairs))
    n = cx.execute("SELECT count(DISTINCT nta_code) FROM nta_adjacency").fetchone()[0]
    print(f"  {len(pairs)} directed pairs over {n} NTAs")
    return polys


# ---------------------------------------------------------------- 2026 fee sales
def step_sales2026(cx, polys):
    print("DOF rolling sales 2026 (vacant land) ...", flush=True)
    rows = soql("usep-8jbt", {"$select": "borough,block,lot,land_square_feet,sale_price,sale_date,building_class_at_time_of,address",
                              "$where": "building_class_at_time_of like 'V%' AND sale_price > 100000 AND sale_date >= '2026-01-01'",
                              "$order": "sale_date"})
    lots = []
    for r in rows:
        bbl = f"{r['borough']}{int(r['block']):05d}{int(r['lot']):04d}"
        lots.append({"bbl": bbl, "borough_name": BORO[r["borough"]], "sale_date": r["sale_date"][:10],
                     "sale_price": num(r["sale_price"]), "land_dof": num(r.get("land_square_feet")), "address": r.get("address")})
    print(f"  {len(lots)} lot rows")
    pl = {}
    bbls = sorted({l["bbl"] for l in lots})
    for i in range(0, len(bbls), 100):
        chunk = bbls[i:i + 100]
        for p in soql("64uk-42ks", {"$select": "bbl,zonedist1,lotarea,bldgarea,latitude,longitude,mih_opt1,mih_opt2,mih_opt3",
                                    "$where": "bbl in(" + ",".join(f"'{b}'" for b in chunk) + ")"}):
            pl[str(p["bbl"]).split(".")[0]] = p
    far = {r[0]: r for r in cx.execute("SELECT zoning_code, max_far_narrow, max_far_qah_narrow FROM far_lookup").fetchall()}
    stations = cx.execute("SELECT lat, lon FROM subway_stations").fetchall()
    peds = cx.execute("SELECT lat, lon, latest_count FROM ped_counts").fetchall()
    bbox = bboxes_of(polys)
    dob = defaultdict(int)
    for i in range(0, len(bbls), 80):
        chunk = bbls[i:i + 80]
        for d in soql("w9ak-ipjd", {"$select": "bbl,job_type,count(*) as n", "$where": "bbl in(" + ",".join(f"'{b}'" for b in chunk) + ")",
                                    "$group": "bbl,job_type"}):
            if d.get("job_type") in ("New Building", "ALT-CO - New Building with Existing Elements to Remain"):
                dob[str(d["bbl"]).split(".")[0]] += int(d["n"])
    for l in lots:
        p = pl.get(l["bbl"], {})
        z = (p.get("zonedist1") or "").strip().upper() or None
        f = far.get(z)
        l["zonedist1"] = z
        l["land_sf"] = l["land_dof"] if l["land_dof"] and l["land_dof"] > 0 else num(p.get("lotarea"))
        l["far"] = float(f[1]) if f and f[1] is not None else None
        l["far_qah"] = float(f[2]) if f and f[2] is not None else l["far"]
        l["resolved"] = bool(p) and l["far"] is not None and (l["land_sf"] or 0) > 0
        l["lat"], l["lon"] = num(p.get("latitude")), num(p.get("longitude"))
        l["mih"] = None if not p else ("Y" if any(str(p.get(k, "")).lower() == "true" for k in ("mih_opt1", "mih_opt2", "mih_opt3")) else "N")
        l["bldgarea"] = num(p.get("bldgarea"))
        l["sale_id"] = f"S-{l['sale_date'].replace('-', '')}-{l['bbl'][0]}-{int(l['sale_price'])}"
    sales = defaultdict(list)
    for l in lots:
        sales[l["sale_id"]].append(l)
    out = []
    for sid, g in sales.items():
        p = max(g, key=lambda x: x["land_sf"] or 0)
        resolved = all(x["resolved"] for x in g)
        land = sum(x["land_sf"] or 0 for x in g) or None
        bsf = round(sum(x["land_sf"] * x["far"] for x in g)) if resolved else None
        bsf_q = round(sum(x["land_sf"] * x["far_qah"] for x in g)) if resolved else None
        lat, lon = p["lat"], p["lon"]
        nta = nta_for(polys, bbox, lon, lat) if lat and lon else None
        sub = round(min((hav_m(lat, lon, a, b) for a, b in stations), default=0)) if lat else None
        zf = {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}.get((p["zonedist1"] or " ")[0], "Other/Unknown")
        if p["zonedist1"] and "/" in p["zonedist1"]:
            zf = "Mixed use (M/R)"
        out.append({"sale_id": sid, "sale_date": p["sale_date"], "sale_year": int(p["sale_date"][:4]), "borough_name": p["borough_name"],
                    "nta_code": nta, "primary_bbl": p["bbl"], "lots_in_sale": len(g), "zonedist1": p["zonedist1"], "zoning_family": zf,
                    "sale_price": p["sale_price"], "land_sf": land, "bsf": bsf, "max_far": round(bsf / land, 2) if bsf and land else None,
                    "price_per_bsf": round(p["sale_price"] / bsf, 2) if bsf else None,
                    "price_per_land_sf": round(p["sale_price"] / land, 2) if land else None, "bsf_qah": bsf_q,
                    "price_per_bsf_qah": round(p["sale_price"] / bsf_q, 2) if bsf_q else None,
                    "mih": "Y" if any(x["mih"] == "Y" for x in g) else ("N" if any(x["mih"] for x in g) else None),
                    "usable_for_model": bool(resolved and bsf and bsf > 0), "subway_dist_m": sub,
                    "dob_nb_filings": sum(dob.get(x["bbl"], 0) for x in g), "lat": lat, "lon": lon,
                    "bldgarea": sum(x["bldgarea"] or 0 for x in g)})
    # outlier thresholds: borough 1st-99th percentile of $/BSF over all usable sales (batch1 + these)
    by_b = defaultdict(list)
    for r in cx.execute("SELECT borough_name, price_per_bsf FROM dev_site_sales WHERE usable_for_model AND source <> 'dof_rolling_2026'").fetchall():
        by_b[r[0]].append(float(r[1]))
    for r in out:
        if r["usable_for_model"]:
            by_b[r["borough_name"]].append(r["price_per_bsf"])

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]
    lim = {b: (q(v, 0.01), q(v, 0.99)) for b, v in by_b.items()}
    cx.execute("DELETE FROM comp_features WHERE sale_id IN (SELECT sale_id FROM dev_site_sales WHERE source = 'dof_rolling_2026')")
    cx.execute("DELETE FROM dev_site_sales WHERE source = 'dof_rolling_2026'")
    n_use = 0
    for r in out:
        lo, hi = lim.get(r["borough_name"], (0, 1e12))
        r["ppbsf_outlier"] = bool(r["usable_for_model"] and ((r["land_sf"] or 0) < 1000 or not (lo <= r["price_per_bsf"] <= hi)))
        n_use += r["usable_for_model"] and not r["ppbsf_outlier"]
        cx.execute("""INSERT INTO dev_site_sales (sale_id, sale_date, sale_year, borough_name, nta_code, primary_bbl, lots_in_sale, zonedist1,
                        zoning_family, sale_price, land_sf, bsf, max_far, price_per_bsf, price_per_land_sf, bsf_qah, price_per_bsf_qah, mih,
                        usable_for_model, ppbsf_outlier, subway_dist_m, dob_nb_filings, lat, lon, source, bldgarea)
                      VALUES (%(sale_id)s,%(sale_date)s,%(sale_year)s,%(borough_name)s,%(nta_code)s,%(primary_bbl)s,%(lots_in_sale)s,%(zonedist1)s,
                        %(zoning_family)s,%(sale_price)s,%(land_sf)s,%(bsf)s,%(max_far)s,%(price_per_bsf)s,%(price_per_land_sf)s,%(bsf_qah)s,
                        %(price_per_bsf_qah)s,%(mih)s,%(usable_for_model)s,%(ppbsf_outlier)s,%(subway_dist_m)s,%(dob_nb_filings)s,%(lat)s,%(lon)s,
                        'dof_rolling_2026',%(bldgarea)s) ON CONFLICT (sale_id) DO NOTHING""", r)
        if r["lat"]:
            best = min(((hav_m(r["lat"], r["lon"], a, b), c) for a, b, c in peds), default=(None, None))
            cx.execute("INSERT INTO comp_features (sale_id, ped_count, ped_dist_m) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                       (r["sale_id"], best[1], round(best[0]) if best[0] is not None else None))
    print(f"  {len(out)} sales, {n_use} model-usable (non-outlier), "
          f"Manhattan usable: {sum(1 for r in out if r['borough_name'] == 'Manhattan' and r['usable_for_model'] and not r['ppbsf_outlier'])}")


# ---------------------------------------------------------------- structure comps
def step_structure(cx):
    print("structure comps (Manhattan + Brooklyn handoff) ...", flush=True)
    d = json.load(open(COMPS_JSON))
    comps = {c["comp_id"]: c for c in d["comps"]}
    n = {"real": 0, "synthetic": 0}
    for r in d["structure_comps_rows"]:
        c = comps[r["source_ref"]]
        syn = bool(c.get("is_synthetic"))
        if r["structure"] == "ground_lease" and not syn:                   # on the total value of the lease, see lease_totals.py
            from lease_totals import lease_total
            how, total = lease_total(c)
            c = {**c, "comp_metric_value": round(total), "lease_total_source": how}
            r = {**r, "price": round(total), "price_per_sf": round(total / float(r["sf"]), 4) if r["sf"] else None,
                 "notes": "GL price = total value of the lease (present value of all rent), sf = lot BSF. " + str(c.get("notes") or "")}
        n["synthetic" if syn else "real"] += 1
        keep = ("comp_id", "synthetic_parent_id", "decision", "tier", "fit_weight", "transfer_mechanism", "rights_sf", "rights_sf_source",
                "unused_bsf", "granting_lot_unused_bsf_est", "term_years_stated", "pv_term_years", "pv_discount_rate_assumed",
                "implied_yr1_rent_flat", "implied_yr1_rent_2pct_bumps", "stated_annual_rent", "expiration_year", "gl_class",
                "lease_event", "zr_sections", "special_district", "split_zone", "grantor_lessor", "grantee_lessee", "crfn",
                "lots_in_deal", "all_bbls", "land_sf", "bsf_wide", "bsf_qah", "dob_nb_filings", "nta_name", "reason", "notes", "lease_total_source")
        cx.execute("""INSERT INTO structure_comps (structure, source, source_ref, bbl, address, nta_code, deal_date, price, sf, price_per_sf,
                        verified, verified_by, lat, lon, notes, is_synthetic, fit_weight, comp_metric_value, comp_metric_sf, lot_bsf,
                        zonedist1, max_far, subway_dist_m, mih, detail)
                      VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                      ON CONFLICT (source_ref) DO UPDATE SET structure = EXCLUDED.structure, source = EXCLUDED.source, bbl = EXCLUDED.bbl,
                        address = EXCLUDED.address, nta_code = EXCLUDED.nta_code, deal_date = EXCLUDED.deal_date, price = EXCLUDED.price,
                        sf = EXCLUDED.sf, price_per_sf = EXCLUDED.price_per_sf, verified = EXCLUDED.verified, verified_by = EXCLUDED.verified_by,
                        lat = EXCLUDED.lat, lon = EXCLUDED.lon, notes = EXCLUDED.notes, is_synthetic = EXCLUDED.is_synthetic,
                        fit_weight = EXCLUDED.fit_weight, comp_metric_value = EXCLUDED.comp_metric_value,
                        comp_metric_sf = EXCLUDED.comp_metric_sf, lot_bsf = EXCLUDED.lot_bsf, zonedist1 = EXCLUDED.zonedist1,
                        max_far = EXCLUDED.max_far, subway_dist_m = EXCLUDED.subway_dist_m, mih = EXCLUDED.mih, detail = EXCLUDED.detail""",
                   (r["structure"], r["source"], r["source_ref"], r["bbl"], r["address"], r["nta_code"], r["deal_date"], r["price"], r["sf"],
                    r["price_per_sf"], bool(r["verified"]) and not syn, r.get("verified_by"), r["lat"], r["lon"], r.get("notes"), syn,
                    float(c.get("fit_weight") if c.get("fit_weight") is not None else 1.0), c.get("comp_metric_value"),
                    c.get("comp_metric_sf"), c.get("bsf"), c.get("zonedist1"), c.get("max_far"), c.get("subway_dist_m"), c.get("mih"),
                    Jsonb({k: c.get(k) for k in keep if c.get(k) is not None})))
    print(f"  loaded {n['real']} real + {n['synthetic']} synthetic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="postgresql:///lotwise")
    ap.add_argument("--steps", default="geo,sales2026,structure")
    a = ap.parse_args()
    steps = a.steps.split(",")
    with psycopg.connect(a.db, autocommit=False) as cx:
        polys = None
        if "geo" in steps or "sales2026" in steps:
            polys = step_geo(cx) if "geo" in steps else nta_polygons()
        if "sales2026" in steps:
            step_sales2026(cx, polys)
        if "structure" in steps:
            step_structure(cx)
        cx.commit()


if __name__ == "__main__":
    main()
