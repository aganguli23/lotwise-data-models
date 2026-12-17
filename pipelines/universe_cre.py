"""One commercial development-site universe, 2003 to today (2026-12-14; before: from 2010, still there with LOTWISE_FROM=2010). Replaces universe_v2 (today's lot file for every sale, houses
included) and universe_2010.

  in      DOF sale over $100K with an NB or DM permit on the lot within 2 years after it, 1 and 2 family homes left out (classes A and B).
          Sites whose only permit came before the sale are kept in the table but marked early_permit and not used
  lots    the lot and zoning file published before the sale (PLUTO 03c ... 25v4), so merged and rezoned lots are measured as they were
          sold. If the lot was rezoned between that file and the sale, or is missing from it, the next file is used
  facts   what stood on the lot, its assessed value and its owner type in that same earlier file (never a later one)
  site    floor area standing no more than the buildable SF, price at least 40% of the city's market value
  clean   clean_universe.py's rules, then robust price limits per borough (log $/BSF, MAD robust standard deviations, set on sales before LIMITS_TO)
Writes dev_sites_03 (2003+; train_only = before 2016) and lot_profiles_sites_03 (sale_id -> profile vector).
Files: pipelines/.cache/hist/{sales,pluto,lib}, .cache/{dof_annualized,bis_nb_dm,dobnow_nb_dm,dobnow_new}.json, .cache/err/sales.json, .cache/lead_test/zma.json
  cd lotwise/final/api && PYTHONPATH=../pipelines/.cache/hist/lib:../pipelines/.cache/lead_test/lib ../models/.venv/bin/python ../pipelines/universe_cre.py"""
import csv
import io
import json
import multiprocessing as mp
import os
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
import deed_facts as DF  # noqa: E402
import universe_2010 as H  # noqa: E402
import universe_v2 as U  # noqa: E402
from mvp_data import BORO, bboxes_of, hav_m, nta_for, nta_polygons, num  # noqa: E402
from lotwise import db, lot_profile as LP  # noqa: E402

# (release, data as of): a sale uses the last release dated before it
REL = [("09v2", "2009-09-01"), ("10v2", "2010-11-01"), ("11v2", "2011-12-01"), ("12v2", "2012-11-01"), ("13v2", "2013-11-01"), ("14v2", "2014-12-01"), ("15v1", "2015-06-01"),
       ("16v2", "2016-12-01"), ("17v1_1", "2017-12-15"), ("18v1", "2018-06-15"), ("18v2_1_csv", "2019-01-15"), ("19v2_csv", "2019-12-01"), ("20v4_csv", "2020-05-01"),
       ("23v3_1_csv", "2023-12-15"), ("24v4_1_csv", "2025-01-15"), ("25v4_csv", "2026-01-15")]
FROM = int(os.environ.get("LOTWISE_FROM", 2003)); SKIP = set(filter(None, os.environ.get("LOTWISE_SKIP", "").split(","))); TAG = os.environ.get("LOTWISE_TAG") or ("" if FROM >= 2010 else "_03")      # LOTWISE_SKIP=floor,deed with LOTWISE_TAG=_ft: a copy without those price filters, to test them (models/chain/filters.py)
if SKIP and TAG in ("", "_03"): raise SystemExit("LOTWISE_SKIP needs its own LOTWISE_TAG")
# from 2003: dev_sites_03 and lot_profiles_sites_03. LOTWISE_FROM=2010: dev_sites and lot_profiles_sites
if FROM < 2010:
    REL = [("03c", "2003-11-01"), ("04c", "2005-01-01"), ("05d", "2006-01-15"), ("06c", "2006-12-01"), ("07c", "2008-03-01"), ("08b", "2008-10-01"), ("09v1", "2009-05-01")] + REL
DATES = [date.fromisoformat(d) for _, d in REL]
MAD = 3.0                                # price outlier limit, in robust standard deviations: the user's choice of 2026-12-16 (3.5 before)
LIMITS_TO = date(2020, 10, 3)            # price limits use only sales before the test period
FARS = ("residfar", "commfar", "facilfar", "mnffar", "affresfar")
KEEP = set("bbl zonedist1 zonedist2 zonedist3 zonedist4 overlay1 spdist1 ltdheight splitzone lotarea lotfront lotdepth xcoord ycoord cd histdist landmark irrlotcode lottype easements bldgarea assessland assesstot yearbuilt unitsres unitstotal numfloors numbldgs bldgclass ownername ownertype latitude longitude".split()) | set(FARS)
WANT: set = set()
DEEDS = json.loads((DF.OUT / "deed_facts.json").read_text()) if (DF.OUT / "deed_facts.json").exists() else {}


def odd_price(rows, LOW=.25):
    """Sales priced far out of line with their 15 most similar earlier sales (2026-12-16, models/chain/odd_round.py): same borough, the 3 years before, at least 8. Similar counts distance, buildable and land size, density, how
    built up the lot is, lots in the sale, city value, zoning type and vacant or not. Far is more than MAD robust deviations on the log scale. They teach the model nothing and are never a comp, but their lots are still
    valued and judged, because an owner cannot know beforehand. The idea is the assessors' (compare a sale with its own group). On 2008 to 2015 it did not change how well ordinary lots are valued."""
    R = sorted(rows, key=lambda r: r["sale_date"]); f = lambda k, d=0.: np.array([float(r[k]) if r[k] is not None else d for r in R]); la, lo, y = f("lat"), f("lon"), np.log(f("price_per_bsf")); d = np.array([r["sale_date"].toordinal() for r in R]); b = np.array([r["borough_name"] for r in R]); bsf = np.maximum(f("bsf"), 1)
    z = lambda v: (v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-6); fam = np.array([r["zoning_family"] for r in R]); vac = np.array([str(r["bldgclass_at_sale"])[:1] == "V" for r in R])
    Z = np.column_stack([z(np.log(bsf)), z(np.log(np.maximum(f("land_sf"), 1))), z(f("max_far")), np.minimum(f("bldgarea") / bsf, 2), np.log(f("lots_in_sale", 1)), np.clip(z(np.log(np.maximum(f("city_value"), 1) / bsf)), -3, 3)]); out = set()
    for k, r in enumerate(R):
        m = np.nonzero((b == b[k]) & (d < d[k]) & (d >= d[k] - 1096))[0]
        if len(m) < 8:
            continue
        km = np.hypot((la[m] - la[k]) * 111.2, (lo[m] - lo[k]) * 84.3); s = np.log(km + .1) ** 2 * (km > .9) + np.abs(Z[m] - Z[k]).sum(1) + (fam[m] != fam[k]) + (vac[m] != vac[k]) + km / 3
        m = m[np.argsort(s, kind="stable")[:15]]; mid = np.median(y[m]); q = max(1.4826 * np.median(np.abs(y[m] - mid)), LOW)
        if abs(y[k] - mid) > MAD * q:
            out.add(r["sale_id"])
    return out


def release(v):
    out = {}
    f = U.CACHE / "hist" / "pluto" / f"{v}.zip"
    with zipfile.ZipFile(f if f.exists() else U.CACHE / "hist" / "old" / "pluto" / f"{v}.zip") as z:
        for name in z.namelist():
            if not name.lower().endswith((".txt", ".csv")):
                continue
            with z.open(name) as fh:
                rd = csv.reader(io.TextIOWrapper(fh, "latin-1"))
                h = [x.strip().lower().lstrip("ï»¿﻿").strip('"') for x in next(rd)]
                h = ["assesstot" if c == "assesstotal" else c for c in h]
                if "bbl" in h:
                    ib, parts = h.index("bbl"), None
                elif {"borocode", "block", "lot"} <= set(h):          # 2003 and 2004 files have no lot number in one piece
                    ib, parts = 0, [h.index(c) for c in ("borocode", "block", "lot")]
                else:
                    continue
                cols = [(i, c) for i, c in enumerate(h) if c in KEEP]
                for r in rd:
                    if parts:
                        try:
                            b = "{}{:05d}{:04d}".format(*(int(r[i]) for i in parts))
                        except (ValueError, IndexError):
                            continue
                    else:
                        b = r[ib].split(".")[0].strip() if len(r) > ib else ""
                    if b in WANT:
                        out[b] = {c: r[i].strip() for i, c in cols if i < len(r)}
    return v, out


def owner_type(name: str, typ: str) -> str:
    n = (name or "").upper()
    if typ in ("C", "M", "O") or re.search(r"\bCITY OF|HOUSING AUTH|DEPT OF|MTA\b", n):
        return "public"
    if re.search(r"CHURCH|TEMPLE|CONGREG|FOUNDATION|SOCIETY|MINISTR|DIOCESE|MOSQUE|SYNAG|HOSPITAL|UNIVERS", n):
        return "nonprofit"
    if re.search(r"ESTATE OF|TRUST|EXECUT|AS TRUSTEE", n):
        return "estate"
    return "company" if re.search(r"\bL\.?L\.?C|CORP|\bINC|REALTY|ASSOC|\bL\.?P\b|\bCO\b|HOLDING|PROPERT|PARTNERS|VENTURE", n) else ("person" if n else "unknown")


def load_permits():
    pm = defaultdict(list)
    for r in json.load(open(U.CACHE / "bis_nb_dm.json")):
        if str(r.get("withdrawal_flag") or "").strip() not in ("", "0", "N"):
            continue
        try:
            d = datetime.strptime(r["pre__filing_date"], "%m/%d/%Y").date()
            b = U.BORO_CODE[r["borough"].strip().upper()] + f"{int(r['block']):05d}{int(r['lot']):04d}"
        except (KeyError, ValueError, TypeError):
            continue
        if d.year >= min(FROM, 2010) - 2:
            pm[b].append((d, r["job_type"]))
    f = U.CACHE / "dobnow_new.json"
    if not f.exists():
        json.dump(U.http.get(f"{U.NYC}/w9ak-ipjd.json", params={"$select": "job_filing_number,job_type,bbl,filing_date,filing_status", "$limit": 50000,
                  "$where": "job_type in('New Building','Full Demolition') AND filing_date>='2026-11-01'"}).raise_for_status().json(), open(f, "w"))
    for r in json.load(open(U.CACHE / "dobnow_nb_dm.json")) + json.load(open(f)):
        if "withdraw" in str(r.get("filing_status") or "").lower() or not r.get("bbl") or not r.get("filing_date"):
            continue
        pm[str(r["bbl"]).split(".")[0]].append((date.fromisoformat(r["filing_date"][:10]), "NB" if r["job_type"] == "New Building" else "DM"))
    return pm


def load_sales():
    out = H.xls_sales()
    for r in json.load(open(U.CACHE / "dof_annualized.json")):
        b = str(r.get("bbl") or "").split(".")[0]
        if len(b) == 10:
            out.append({"bbl": b, "d": date.fromisoformat(r["sale_date"][:10]), "price": float(r["sale_price"]), "land": num(r.get("land_square_feet")), "cls": r.get("building_class_at_time_of") or "", "tax": r.get("tax_class_at_time_of_sale") or ""})
    for r in json.load(open(U.CACHE / "err" / "sales.json")):
        if r["sale_date"] >= "2026" and float(r["sale_price"]) > U.MIN_PRICE:
            out.append({"bbl": r["bbl"], "d": date.fromisoformat(r["sale_date"][:10]), "price": float(r["sale_price"]), "land": num(r.get("land_square_feet")), "cls": r.get("building_class_at_time_of") or "", "tax": ""})
    return out


def main():
    global WANT
    pm, sales = load_permits(), load_sales()
    print(len(sales), "sales over $100K", flush=True)
    sid = lambda s: f"S-{s['d'].isoformat().replace('-', '')}-{s['bbl'][0]}-{int(s['price'])}"  # noqa: E731
    G = defaultdict(dict)
    for s in sales:
        G[sid(s)].setdefault(s["bbl"], s)
    hits, houses = {}, 0
    for k, g in G.items():
        p = [x for b, s in g.items() for x in pm.get(b, []) if -730 <= (x[0] - s["d"]).days <= 730]
        if not p:
            continue
        if all(re.match(r"^[AB]", s["cls"]) for s in g.values()):
            houses += 1
            continue
        hits[k] = (g, p)
    WANT = {b for g, _ in hits.values() for b in g}
    print(f"permit within 2 years of the sale: {len(hits)} commercial, {houses} one and two family homes left out; {len(WANT)} lots", flush=True)
    with mp.get_context("fork").Pool(6) as pool:
        plu = dict(pool.imap_unordered(release, [v for v, _ in REL]))
    print("lots found:", {v: len(plu[v]) for v, _ in REL}, flush=True)
    now, prof_rows, by_block, zone_far = {}, json.load(open(U.CACHE / "pluto_profile_rows.json")), {}, defaultdict(Counter)
    prof_rows = prof_rows if isinstance(prof_rows, dict) else {str(r["bbl"]).split(".")[0]: r for r in prof_rows}
    for b, r in prof_rows.items():
        if r:
            by_block.setdefault(b[:6], r)
            zone_far[str(r.get("zonedist1") or "").upper()][tuple(str(r.get(k) or 0) for k in FARS)] += 1
    for r in json.load(open(U.CACHE / "pluto_full.json")):
        b = str(r["bbl"]).split(".")[0]
        if b in WANT:
            now[b] = r
    from shapely import STRtree, points
    from shapely.geometry import shape
    zf = [f for f in json.load(open(U.CACHE / "lead_test" / "zma.json")) if f["geometry"] and f["properties"]["EFFECTIVE"] and f["properties"]["STATUS"] == "1"]
    tree, zd = STRtree([shape(f["geometry"]).buffer(0) for f in zf]), [date.fromtimestamp(f["properties"]["EFFECTIVE"] / 1000) for f in zf]

    def where(r, b):
        x, y = num(r.get("xcoord")) or 0, num(r.get("ycoord")) or 0
        if x > 0 and y > 0:
            return H.ny_latlon(x, y)
        s = now.get(b) or {}
        return (float(s["latitude"]), float(s["longitude"])) if s.get("latitude") else None
    with psycopg.connect("postgresql:///lotwise") as cx:
        far = {r[0]: float(r[1]) for r in cx.execute("SELECT zoning_code, max_far_narrow FROM far_lookup WHERE max_far_narrow IS NOT NULL")}
        qah = {r[0]: float(r[1]) for r in cx.execute("SELECT zoning_code, greatest(max_far_qah_narrow, max_far_narrow) FROM far_lookup WHERE max_far_narrow IS NOT NULL")}
        stations = np.array(cx.execute("SELECT lat, lon FROM subway_stations").fetchall(), float)
        polys = nta_polygons(); bbox = bboxes_of(polys)
        out, why = [], Counter()
        for k, (g, p) in hits.items():
            d = next(iter(g.values()))["d"]
            i0 = max(sum(x < d for x in DATES) - 1, 0)
            lots, bad = [], None
            for b, s in g.items():
                i = next((i for i in range(i0, min(i0 + 3, len(REL))) if b in plu[REL[i][0]]), None)
                if i is None:
                    bad = "lot not in the files around the sale"; break
                r = plu[REL[i][0]][b]; loc = where(r, b)
                if loc is None:
                    bad = "no location"; break
                rz = [zd[j] for j in tree.query(points(loc[1], loc[0]), predicate="within")]
                if any(DATES[i] < x <= d for x in rz):           # rezoned after the file but before the sale: the next file has the zoning it sold under
                    n = next((j for j in range(i + 1, len(REL)) if DATES[j] >= max(x for x in rz if x <= d) and b in plu[REL[j][0]]), None)
                    if n is not None:
                        r = {**r, **{c: plu[REL[n][0]][b].get(c) for c in ("zonedist1", "zonedist2", "zonedist3", "zonedist4", "overlay1", "spdist1") + FARS}}
                fact = next((plu[REL[j][0]][b] for j in range(i0, -1, -1) if b in plu[REL[j][0]]), {})   # building, assessment, owner: never from a later file
                z = str(r.get("zonedist1") or "").upper().strip(); dof, pl = s["land"] or 0, num(r.get("lotarea")) or 0
                land = pl or dof                          # the lot file is the better record (sites where the two differ miss by 80% or more)
                clash = bool(dof > 0 and pl > 0 and abs(np.log(dof / pl)) > np.log(1.25))
                lots.append({"bbl": b, "r": r, "z": z, "land": land or 0, "clash": clash, "far": far.get(z), "far_qah": qah.get(z), "front": num(r.get("lotfront")), "cls": s["cls"], "tax": s["tax"], "loc": loc, "fact": fact})
            # sites where the sale record and the lot file disagree on land size used to be left out. Letting them in made ordinary sales better valued (models/chain/mismatch.py, 2026-12-16)
            if bad is None and any(x["far"] is None or x["land"] <= 0 for x in lots):
                bad = "zoning or land SF not resolvable"
            if bad:
                why[bad] += 1; continue
            m = max(lots, key=lambda x: x["land"]); land, bsf = sum(x["land"] for x in lots), round(sum(x["land"] * x["far"] for x in lots))
            if bsf <= 0:
                why["no buildable SF"] += 1; continue
            b, r, (lat, lon) = m["bbl"], m["r"], m["loc"]; price = next(iter(g.values()))["price"]
            S_ = lambda c: (lambda v: sum(v) if v else None)([num(x["fact"].get(c)) or 0 for x in lots if x["fact"]])
            fam = "Mixed use (M/R)" if "/" in m["z"] else {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}.get(m["z"][:1], "Other/Unknown")
            f = m["fact"]
            # a new building filed before the sale and finished by then was sold as a building: its year built in any later file tells
            nb = [q[0] for q in p if q[1] == "NB" and q[0] <= d]
            if nb and not any(q[0] > d for q in p):
                yb = max((num((plu[v].get(x["bbl"]) or {}).get("yearbuilt")) or 0) for v, _ in REL for x in lots)
                if min(nb).year <= yb <= d.year:
                    why["new building already finished when sold"] += 1; continue
            after = [q[0] for q in p if q[0] > d]; fp = min(after) if after else max(q[0] for q in p)     # when the permit made it a known site
            out.append({"sale_id": k, "sale_date": d, "sale_year": d.year, "borough_name": BORO[b[0]], "nta_code": nta_for(polys, bbox, lon, lat), "primary_bbl": b, "lots_in_sale": len(lots),
                        "zonedist1": m["z"], "zoning_family": fam, "sale_price": price, "land_sf": land, "bsf": bsf, "max_far": round(bsf / land, 2), "price_per_bsf": round(price / bsf, 2),
                        "mih": "N", "usable_for_model": True, "ppbsf_outlier": False, "subway_dist_m": round(float(np.min(np.hypot((stations[:, 0] - lat) * 111200, (stations[:, 1] - lon) * 84300)))),
                        "lat": lat, "lon": lon, "source": "dof", "lotfront": sum(x["front"] or 0 for x in lots) or None, "first_permit_date": fp, "permit_types": ",".join(sorted({q[1] for q in p})),
                        "bldgclass_at_sale": m["cls"], "tax_class_at_sale": m["tax"], "exclude_reason": None, "bldgarea": S_("bldgarea"), "assess_total": S_("assesstot"), "assess_land": S_("assessland"),
                        "year_built": (lambda y: y if y and 1800 < y < 2030 else None)(num(f.get("yearbuilt"))), "units_res": S_("unitsres"), "floors": num(f.get("numfloors")), "owner_type": owner_type(f.get("ownername", ""), f.get("ownertype", "")), "city_value": None, "bsf_qah": round(sum(x["land"] * (x["far_qah"] or x["far"]) for x in lots)), "overlay": bool((r.get("overlay1") or "").strip()), "special": bool((r.get("spdist1") or "").strip()), "split_zone": bool((r.get("zonedist2") or "").strip()),
                        "train_only": d.year < 2016, "fresh": d > date(2026, 9, 25) or fp > date(2026, 11, 17), "permit_before": not after, "_r": r})
        print(f"measured: {len(out)}; left out {dict(why)}", flush=True)
        al = defaultdict(list)
        for r in out:
            al[r["primary_bbl"]].append((r["sale_date"], r["price_per_bsf"]))
        for r in out:
            c, b = r["bldgclass_at_sale"], r["primary_bbl"]; w = [(d, q) for d, q in al[b] if abs((d - r["sale_date"]).days) <= 730]
            r["exclude_reason"] = ("condo_unit_class" if re.match(r"^R[0-9A-Z]", c) else "condo_lot" if 1001 <= int(b[6:]) <= 7599 else "house" if re.match(r"^[AB]", c)
                                   else "coop_resale" if H.JUNK.match(c) and len(w) >= 2 else "same_day_split" if sum(d == r["sale_date"] for d, _ in w) >= 2 else None)
        out.sort(key=lambda r: r["sale_date"])
        for bo in BORO.values():
            ok = [r for r in out if r["borough_name"] == bo and not r["exclude_reason"]]
            for r in ok:
                near = [q["price_per_bsf"] for q in ok if 0 < (r["sale_date"] - q["sale_date"]).days <= 730]
                if "floor" not in SKIP and near and r["price_per_bsf"] < .1 * statistics.median(near):
                    r["exclude_reason"] = "below_floor"
            for era in ((range(2003, 2010),) if FROM < 2010 else ()) + (range(2010, 2016), range(2016, 2100)):
                l = np.array([np.log(r["price_per_bsf"]) for r in ok if not r["exclude_reason"] and r["sale_year"] in era and r["sale_date"] < LIMITS_TO])
                mid, s = np.median(l), 1.4826 * np.median(np.abs(l - np.median(l)))
                for r in ok:
                    if r["sale_year"] in era:
                        r["ppbsf_outlier"] = bool(abs(np.log(r["price_per_bsf"]) - mid) > MAD * s)
        # what makes a sale a development site sale at market price (same rules for a site being tested and for its comps)
        for r in out:
            if r["exclude_reason"]:
                continue
            one = str(r["tax_class_at_sale"] or "").strip().startswith("1") or (not str(r["tax_class_at_sale"] or "").strip() and r["bldgclass_at_sale"][:2] in ("C0", "V0"))
            r["city_value"] = (r["assess_total"] or 0) / (0.06 if one else 0.45)          # the city's market value behind the assessment
            r["exclude_reason"] = ("early_permit" if r["permit_before"] else "overbuilt" if (r["bldgarea"] or 0) > r["bsf"] and r["bldgclass_at_sale"][:1] != "V"      # no buildable SF left to sell
                                   else "deed: " + DF.problem(DEEDS.get(r["sale_id"])) if "deed" not in SKIP and DF.problem(DEEDS.get(r["sale_id"])) else None)      # never an ordinary sale of the whole lot
        odd = odd_price([r for r in out if not r["exclude_reason"] and not r["ppbsf_outlier"]])
        for r in out:
            r["usable_for_model"], r["odd_price"] = r["exclude_reason"] is None, r["sale_id"] in odd
        print("cleaning:", dict(Counter(r["exclude_reason"] or ("price outlier" if r["ppbsf_outlier"] else "kept") for r in out)))
        print("priced out of line with similar sales, not used for training or as comps:", len(odd))
        cols = [c for c in out[0] if c != "_r"]; cx.execute("ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS odd_price boolean DEFAULT false")
        cx.execute(f"DROP TABLE IF EXISTS lot_profiles_sites{TAG}"); cx.execute(f"DROP TABLE IF EXISTS dev_sites{TAG}")
        cx.execute(f"""CREATE TABLE dev_sites{TAG} (LIKE dev_site_sales INCLUDING DEFAULTS, assess_total numeric, assess_land numeric, year_built int, units_res numeric, floors numeric,
                      owner_type text, city_value numeric, overlay boolean, special boolean, split_zone boolean, train_only boolean, fresh boolean, permit_before boolean, PRIMARY KEY (sale_id))""")
        with cx.cursor() as cur:
            cur.executemany(f"INSERT INTO dev_sites{TAG} ({','.join(cols)}) VALUES ({','.join('%(' + c + ')s' for c in cols)})", [{c: r[c] for c in cols} for r in out])
        cx.execute(f"CREATE TABLE lot_profiles_sites{TAG} (sale_id text PRIMARY KEY REFERENCES dev_sites{TAG}(sale_id), vec real[] NOT NULL)"); cx.commit()
        db.pool.open()

        def prof(r):
            h, t = r["_r"], prof_rows.get(r["primary_bbl"]) or by_block.get(r["primary_bbl"][:6]) or {}
            p = {**t, **{k: v for k, v in h.items() if v not in ("", None)}}
            for k in ("zonedist1", "zonedist2", "zonedist3", "zonedist4", "overlay1", "spdist1", "ltdheight", "histdist", "landmark", "splitzone", "irrlotcode", "lottype"):
                p[k] = h.get(k) or None
            fars = zone_far.get(r["zonedist1"])
            if fars:
                p.update(dict(zip(FARS, fars.most_common(1)[0][0])))
            p.update({"latitude": r["lat"], "longitude": r["lon"], "bbl": r["primary_bbl"], "mih_opt1": None, "mih_opt2": None, "mih_opt3": None, "mih_opt4": None,
                      "lotarea": num(h.get("lotarea")), "lotfront": num(h.get("lotfront")), "lotdepth": num(h.get("lotdepth")), "cd": str(h.get("cd") or "").split(".")[0].strip()})
            return r["sale_id"], LP.vector(p)
        with ThreadPoolExecutor(8) as ex, cx.cursor() as cur:
            cur.executemany(f"INSERT INTO lot_profiles_sites{TAG} VALUES (%s, %s)", list(ex.map(prof, [r for r in out if r["usable_for_model"]])))
        cx.commit()
        for q in ("SELECT sale_year, count(*), count(*) FILTER (WHERE borough_name IN ('Manhattan','Brooklyn')) FROM dev_sites WHERE usable_for_model AND NOT ppbsf_outlier GROUP BY 1 ORDER BY 1",
                  "SELECT fresh, count(*) FROM dev_sites WHERE usable_for_model AND NOT ppbsf_outlier GROUP BY 1",
                  "SELECT 'no facts', count(*) FILTER (WHERE assess_total IS NULL), count(*) FROM dev_sites WHERE usable_for_model"):
            print(cx.execute(q.replace("dev_sites", f"dev_sites{TAG}")).fetchall())


if __name__ == "__main__":
    main()
