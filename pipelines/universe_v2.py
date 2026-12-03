"""Development-site comp universe v2 (replaces "vacant land sales"). Run on the Mac, from api/:

  .venv/bin/python ../pipelines/universe_v2.py --db postgresql:///lotwise [--refresh]

A sale is a development-site comp when an NB or DM permit was filed on (any of) its lot(s) AFTER the sale. The first such
filing date is stored, so the engine can require "permit filed between the comp's sale and the valuation date".

Sources (NYC Open Data):
  permits  BIS job filings ic3t-wcy2 (job_type NB / DM, not withdrawn) + DOB NOW w9ak-ipjd (New Building / Full Demolition)
  sales    DOF annualized w2pb-icbu (2016-2025, every class) + DOF rolling usep-8jbt (2026), price over $100K
  lots     PLUTO 64uk-42ks (zoning, lot area, frontage), zoning-table FAR (far_lookup) -> BSF = land SF x max FAR
Rules (PLAN_mvp_v1.md, comp universe v2):
  multi-lot sales grouped by date + borough + price (DOF repeats the price on every lot), qualify if any lot has a permit
  $/BSF = price / BSF; outlier = more than 3 SD from the mean raw $/BSF of its borough (usable sales)
  lotfront kept (sum over the sale's lots) for the engine's frontage filter (>= 25 ft and 0.5x-2x the subject)
Big pulls are cached in pipelines/.cache (gitignored); --refresh re-downloads."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import httpx
import psycopg

from mvp_data import BORO, ENV, bboxes_of, hav_m, nta_for, nta_polygons, num

NYC = "https://data.cityofnewyork.us/resource"
CACHE = Path(__file__).resolve().parent / ".cache"
http = httpx.Client(timeout=180, headers={"X-App-Token": ENV.get("SOCRATA_APP_TOKEN", "")})
BORO_CODE = {"MANHATTAN": "1", "BRONX": "2", "BROOKLYN": "3", "QUEENS": "4", "STATEN ISLAND": "5"}
MIN_PRICE = 100_000


def pull(ds: str, params: dict, name: str, refresh: bool) -> list[dict]:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{name}.json"
    if f.exists() and not refresh:
        return json.load(open(f))
    out, off, page = [], 0, 50000
    while True:
        rows = http.get(f"{NYC}/{ds}.json", params={**params, "$limit": page, "$offset": off, "$order": ":id"}).raise_for_status().json()
        out += rows
        print(f"    {name}: {len(out)}", flush=True)
        if len(rows) < page:
            break
        off += page
    json.dump(out, open(f, "w"))
    return out


def permits(refresh: bool) -> dict[str, list[tuple[date, str]]]:
    by = defaultdict(list)
    bis = pull("ic3t-wcy2", {"$select": "job__,job_type,borough,block,lot,pre__filing_date,withdrawal_flag",
                             "$where": "job_type in('NB','DM')"}, "bis_nb_dm", refresh)
    for r in bis:
        if str(r.get("withdrawal_flag") or "").strip() not in ("", "0", "N"):
            continue
        try:
            d = datetime.strptime(r["pre__filing_date"], "%m/%d/%Y").date()
            bbl = BORO_CODE[r["borough"].strip().upper()] + f"{int(r['block']):05d}{int(r['lot']):04d}"
        except (KeyError, ValueError, TypeError):
            continue
        if d.year >= 2016:
            by[bbl].append((d, r["job_type"]))
    now = pull("w9ak-ipjd", {"$select": "job_filing_number,job_type,bbl,filing_date,filing_status",
                             "$where": "job_type in('New Building','Full Demolition')"}, "dobnow_nb_dm", refresh)
    for r in now:
        if "withdraw" in str(r.get("filing_status") or "").lower() or not r.get("bbl") or not r.get("filing_date"):
            continue
        bbl = str(r["bbl"]).split(".")[0]
        if len(bbl) == 10:
            by[bbl].append((date.fromisoformat(r["filing_date"][:10]), "NB" if r["job_type"] == "New Building" else "DM"))
    for v in by.values():
        v.sort()
    return by


def sales(refresh: bool) -> list[dict]:
    a = pull("w2pb-icbu", {"$select": "bbl,borough,building_class_at_time_of,tax_class_at_time_of_sale,land_square_feet,sale_price,sale_date,latitude,longitude,address",
                           "$where": f"sale_price > {MIN_PRICE}"}, "dof_annualized", refresh)
    b = pull("usep-8jbt", {"$select": "borough,block,lot,building_class_at_time_of,tax_class_at_time_of_sale,land_square_feet,sale_price,sale_date,address",
                           "$where": f"sale_price > {MIN_PRICE} AND sale_date >= '2026-01-01'"}, "dof_rolling_2026", refresh)
    out = []
    for r in a:
        bbl = str(r.get("bbl") or "").split(".")[0]
        if len(bbl) == 10:
            out.append({**r, "bbl": bbl, "src": "dof_annualized"})
    for r in b:
        try:
            bbl = f"{r['borough']}{int(r['block']):05d}{int(r['lot']):04d}"
        except (KeyError, ValueError):
            continue
        out.append({**r, "bbl": bbl, "src": "dof_rolling_2026"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="postgresql:///lotwise")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    print("permits ...", flush=True)
    pm = permits(a.refresh)
    print(f"  lots with an NB/DM filing since 2016: {len(pm)}")
    print("sales ...", flush=True)
    all_sales = sales(a.refresh)
    lots = []
    for r in all_sales:
        d = date.fromisoformat(r["sale_date"][:10])
        later = [p for p in pm.get(r["bbl"], []) if p[0] > d]
        if not later:
            continue
        lots.append({"bbl": r["bbl"], "sale_date": d, "price": num(r["sale_price"]), "land_dof": num(r.get("land_square_feet")),
                     "bclass": r.get("building_class_at_time_of"), "tax_class": r.get("tax_class_at_time_of_sale"),
                     "first_permit": later[0][0], "permit_types": sorted({p[1] for p in later}), "src": r["src"],
                     "lat": num(r.get("latitude")), "lon": num(r.get("longitude")), "address": r.get("address")})
    print(f"  sale lots followed by an NB/DM filing: {len(lots)}")
    with psycopg.connect(a.db) as cx:
        far = {r[0]: r for r in cx.execute("SELECT zoning_code, max_far_narrow, max_far_qah_narrow FROM far_lookup").fetchall()}
        print("PLUTO ...", flush=True)
        bbls = sorted({l["bbl"] for l in lots})
        pl = {}
        cache = CACHE / "pluto_universe.json"
        if cache.exists() and not a.refresh:
            pl = json.load(open(cache))
        todo = [b for b in bbls if b not in pl]
        for i in range(0, len(todo), 150):
            chunk = todo[i:i + 150]
            rows = http.get(f"{NYC}/64uk-42ks.json", params={
                "$select": "bbl,zonedist1,lotarea,lotfront,lotdepth,latitude,longitude,mih_opt1,mih_opt2,mih_opt3",
                "$where": "bbl in(" + ",".join(f"'{b}'" for b in chunk) + ")", "$limit": 5000}).raise_for_status().json()
            for p in rows:
                pl[str(p["bbl"]).split(".")[0]] = p
            for b in chunk:
                pl.setdefault(b, {})
            if i % 3000 == 0:
                print(f"    pluto {i + len(chunk)}/{len(todo)}", flush=True)
                json.dump(pl, open(cache, "w"))
        json.dump(pl, open(cache, "w"))
        for l in lots:
            p = pl.get(l["bbl"]) or {}
            z = (p.get("zonedist1") or "").strip().upper() or None
            f = far.get(z)
            l["zonedist1"] = z
            l["land_sf"] = l["land_dof"] if l["land_dof"] and l["land_dof"] > 0 else num(p.get("lotarea"))
            l["far"] = float(f[1]) if f and f[1] is not None else None
            l["far_qah"] = float(f[2]) if f and f[2] is not None else l["far"]
            l["lotfront"] = num(p.get("lotfront"))
            l["resolved"] = bool(p) and l["far"] is not None and (l["land_sf"] or 0) > 0
            l["lat"] = l["lat"] or num(p.get("latitude"))
            l["lon"] = l["lon"] or num(p.get("longitude"))
            l["mih"] = None if not p else ("Y" if any(str(p.get(k, "")).lower() == "true" for k in ("mih_opt1", "mih_opt2", "mih_opt3")) else "N")
            l["sale_id"] = f"S-{l['sale_date'].isoformat().replace('-', '')}-{l['bbl'][0]}-{int(l['price'])}"
        # DOF repeats a multi-lot sale's full price on every lot: group, including lots of the same sale WITHOUT a permit
        print("grouping sales ...", flush=True)
        siblings = defaultdict(list)
        keys = {l["sale_id"] for l in lots}
        for r in all_sales:
            sid = f"S-{r['sale_date'][:10].replace('-', '')}-{r['bbl'][0]}-{int(float(r['sale_price']))}"
            if sid in keys:
                siblings[sid].append(r["bbl"])
        by = defaultdict(list)
        for l in lots:
            by[l["sale_id"]].append(l)
        polys = nta_polygons()
        bbox = bboxes_of(polys)
        stations = cx.execute("SELECT lat, lon FROM subway_stations").fetchall()
        peds = cx.execute("SELECT lat, lon, latest_count FROM ped_counts").fetchall()
        out = []
        for sid, g in by.items():
            all_bbls = sorted(set(siblings.get(sid, [])) | {x["bbl"] for x in g})
            missing = [b for b in all_bbls if b not in {x["bbl"] for x in g}]
            # lots of the same sale that had no permit: still part of the land bought, add their land and FAR
            for b in missing:
                p = pl.get(b) or {}
                z = (p.get("zonedist1") or "").strip().upper() or None
                f = far.get(z)
                g.append({"bbl": b, "land_sf": num(p.get("lotarea")), "far": float(f[1]) if f and f[1] is not None else None,
                          "far_qah": float(f[2]) if f and f[2] is not None else None, "lotfront": num(p.get("lotfront")),
                          "resolved": bool(p) and bool(f and f[1] is not None) and (num(p.get("lotarea")) or 0) > 0,
                          "zonedist1": z, "mih": None, "lat": num(p.get("latitude")), "lon": num(p.get("longitude")),
                          "first_permit": None, "permit_types": [], **{k: g[0][k] for k in ("sale_date", "price", "bclass", "tax_class", "src")}})
            p = max(g, key=lambda x: x["land_sf"] or 0)
            resolved = all(x["resolved"] for x in g)
            land = sum(x["land_sf"] or 0 for x in g) or None
            bsf = round(sum(x["land_sf"] * x["far"] for x in g)) if resolved else None
            bsf_q = round(sum(x["land_sf"] * (x["far_qah"] or x["far"]) for x in g)) if resolved else None
            lat, lon = p["lat"], p["lon"]
            nta = nta_for(polys, bbox, lon, lat) if lat and lon else None
            sub = round(min((hav_m(lat, lon, s1, s2) for s1, s2 in stations), default=0)) if lat else None
            ped = min(((hav_m(lat, lon, q1, q2), c) for q1, q2, c in peds), default=(None, None)) if lat else (None, None)
            zf = {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}.get((p["zonedist1"] or " ")[0], "Other/Unknown")
            if p["zonedist1"] and "/" in p["zonedist1"]:
                zf = "Mixed use (M/R)"
            first = min(x["first_permit"] for x in g if x["first_permit"])
            out.append({"sale_id": sid, "sale_date": p["sale_date"], "sale_year": p["sale_date"].year, "borough_name": BORO[p["bbl"][0]],
                        "nta_code": nta, "primary_bbl": p["bbl"], "lots_in_sale": len(g), "zonedist1": p["zonedist1"], "zoning_family": zf,
                        "sale_price": p["price"], "land_sf": land, "bsf": bsf, "max_far": round(bsf / land, 2) if bsf and land else None,
                        "price_per_bsf": round(p["price"] / bsf, 2) if bsf else None,
                        "price_per_land_sf": round(p["price"] / land, 2) if land else None, "bsf_qah": bsf_q,
                        "price_per_bsf_qah": round(p["price"] / bsf_q, 2) if bsf_q else None,
                        "mih": "Y" if any(x["mih"] == "Y" for x in g) else ("N" if any(x["mih"] for x in g) else None),
                        "usable_for_model": bool(resolved and bsf and bsf > 0), "subway_dist_m": sub,
                        "dob_nb_filings": sum(1 for x in g for t in x["permit_types"] if t == "NB"), "lat": lat, "lon": lon,
                        "lotfront": sum(x["lotfront"] or 0 for x in g) or None, "first_permit_date": first,
                        "permit_types": ",".join(sorted({t for x in g for t in x["permit_types"]})),
                        "bldgclass_at_sale": p["bclass"], "tax_class_at_sale": p["tax_class"], "source": p["src"],
                        "ped_count": ped[1], "ped_dist_m": round(ped[0]) if ped[0] is not None else None})
        # 3 SD outliers on raw $/BSF by borough
        stats = {}
        for b in BORO.values():
            xs = [r["price_per_bsf"] for r in out if r["usable_for_model"] and r["borough_name"] == b]
            stats[b] = (statistics.mean(xs), statistics.pstdev(xs)) if len(xs) > 2 else (0, math.inf)
        for r in out:
            m, sd = stats[r["borough_name"]]
            r["ppbsf_outlier"] = bool(r["usable_for_model"] and abs(r["price_per_bsf"] - m) > 3 * sd)
        print("writing dev_site_sales ...", flush=True)
        cx.execute("CREATE TABLE IF NOT EXISTS dev_site_sales_v1 AS SELECT * FROM dev_site_sales")
        cx.execute("TRUNCATE dev_site_sales CASCADE")
        with cx.cursor() as cur:
            cur.executemany("""INSERT INTO dev_site_sales (sale_id, sale_date, sale_year, borough_name, nta_code, primary_bbl, lots_in_sale,
                    zonedist1, zoning_family, sale_price, land_sf, bsf, max_far, price_per_bsf, price_per_land_sf, bsf_qah, price_per_bsf_qah,
                    mih, usable_for_model, ppbsf_outlier, subway_dist_m, dob_nb_filings, lat, lon, source, lotfront, first_permit_date,
                    permit_types, bldgclass_at_sale, tax_class_at_sale)
                  VALUES (%(sale_id)s,%(sale_date)s,%(sale_year)s,%(borough_name)s,%(nta_code)s,%(primary_bbl)s,%(lots_in_sale)s,
                    %(zonedist1)s,%(zoning_family)s,%(sale_price)s,%(land_sf)s,%(bsf)s,%(max_far)s,%(price_per_bsf)s,%(price_per_land_sf)s,
                    %(bsf_qah)s,%(price_per_bsf_qah)s,%(mih)s,%(usable_for_model)s,%(ppbsf_outlier)s,%(subway_dist_m)s,%(dob_nb_filings)s,
                    %(lat)s,%(lon)s,%(source)s,%(lotfront)s,%(first_permit_date)s,%(permit_types)s,%(bldgclass_at_sale)s,%(tax_class_at_sale)s)
                  ON CONFLICT (sale_id) DO NOTHING""", out)
            cur.executemany("INSERT INTO comp_features (sale_id, ped_count, ped_dist_m) VALUES (%(sale_id)s, %(ped_count)s, %(ped_dist_m)s) ON CONFLICT DO NOTHING", out)
        cx.commit()
        n_use = sum(1 for r in out if r["usable_for_model"] and not r["ppbsf_outlier"])
        print(json.dumps({"sales": len(out), "usable_non_outlier": n_use,
                          "outliers": sum(r["ppbsf_outlier"] for r in out),
                          "by_borough": {b: sum(1 for r in out if r["borough_name"] == b and r["usable_for_model"] and not r["ppbsf_outlier"]) for b in BORO.values()},
                          "vacant_class": sum(1 for r in out if (r["bldgclass_at_sale"] or "").startswith("V")),
                          "outlier_thresholds": {b: [round(m - 3 * sd), round(m + 3 * sd)] for b, (m, sd) in stats.items()}}, indent=1, default=str))


if __name__ == "__main__":
    main()
