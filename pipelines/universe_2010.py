"""Development-site sales 2010 to 2015, to TRAIN the land $/BSF comp picker on a longer history (2026-12-14).

They go to their own tables (dev_site_sales_hist, lot_profiles_hist) and are never comps in a seller's valuation, never used
for the air rights / ground lease multiples and never shown in the value history. Same definition as universe_v2.py, with
each sale measured on the zoning and lot records of ITS time instead of today's:
  sales    DOF annualized sales spreadsheets 2010-2015, every class, price over $100K
  permits  the same BIS / DOB NOW NB and DM filings, first one after the sale
  lots     the MapPLUTO/PLUTO release published before the sale year (2010 sale -> 09v2 ... 2015 sale -> 14v2), next release as fallback
  BSF      land SF x max FAR of the zoning district the lot had then
Cleaning = clean_universe.py's rules. Price outlier limits are set by the trainer, from training sales only.

Files (nyc.gov, cached in pipelines/.cache/hist, gitignored): sales/<year>_<borough>.xls, pluto/<release>.zip, lib/ (xlrd)
  cd lotwise/final/api && PYTHONPATH=../pipelines/.cache/hist/lib ../models/.venv/bin/python ../pipelines/universe_2010.py"""
import csv
import io
import json
import math
import os
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import psycopg
import xlrd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
import universe_v2 as U  # noqa: E402
from mvp_data import BORO, bboxes_of, hav_m, nta_for, nta_polygons, num  # noqa: E402
from lotwise import db, lot_profile as LP  # noqa: E402

HIST = U.CACHE / "hist"
YEARS = range(2010, 2016)
RELEASES = ["09v2", "10v2", "11v2", "12v2", "13v2", "14v2", "15v1"]
JUNK = re.compile(r"^(C6|C8|D0|D4|A8)")


def xls_sales() -> list[dict]:
    out = []
    old = sorted((HIST / "old" / "sales").glob("*.xls")) if int(os.environ.get("LOTWISE_FROM", 2003)) < 2010 else []      # 2003 to 2009
    for f in old + sorted((HIST / "sales").glob("*.xls")):
        s = xlrd.open_workbook(str(f), logfile=io.StringIO()).sheet_by_index(0)
        h, n0 = None, len(out)
        for i in range(s.nrows):
            v = s.row_values(i)
            if h is None:
                if str(v[0]).strip().upper() == "BOROUGH":
                    h = [" ".join(str(c).split()).upper() for c in v]
                continue
            r = dict(zip(h, v))
            try:
                price, d = float(r["SALE PRICE"]), date(1899, 12, 30) + timedelta(int(float(r["SALE DATE"])))
                bbl = f"{int(float(r['BOROUGH']))}{int(float(r['BLOCK'])):05d}{int(float(r['LOT'])):04d}"
            except (ValueError, TypeError):
                continue
            if price > U.MIN_PRICE and len(bbl) == 10:
                cl = next((str(r[k]).strip() for k in h if k.startswith("BUILDING CLASS AT TIME")), "")
                tx = next((str(r[k]).strip().split(".")[0] for k in h if k.startswith("TAX CLASS AT TIME")), "")
                out.append({"bbl": bbl, "d": d, "price": price, "land": num(r.get("LAND SQUARE FEET")), "cls": cl, "tax": tx})
        assert h and len(out) > n0, f
    return out


def ny_latlon(x: float, y: float) -> tuple[float, float]:
    """NY State Plane Long Island (NAD83, US feet) -> latitude, longitude."""
    a, f, ft = 6378137.0, 1 / 298.257222101, 1200 / 3937
    e = math.sqrt(2 * f - f * f)
    p1, p2, p0, l0 = (math.radians(v) for v in (40 + 40 / 60, 41 + 2 / 60, 40 + 10 / 60, -74.0))
    m = lambda p: math.cos(p) / math.sqrt(1 - (e * math.sin(p)) ** 2)  # noqa: E731
    t = lambda p: math.tan(math.pi / 4 - p / 2) / ((1 - e * math.sin(p)) / (1 + e * math.sin(p))) ** (e / 2)  # noqa: E731
    n = (math.log(m(p1)) - math.log(m(p2))) / (math.log(t(p1)) - math.log(t(p2)))
    F = m(p1) / (n * t(p1) ** n)
    r0 = a * F * t(p0) ** n
    dx, dy = x * ft - 300000.0, r0 - y * ft
    r = math.hypot(dx, dy)
    tt, p = (r / (a * F)) ** (1 / n), 0.0
    for _ in range(8):
        p = math.pi / 2 - 2 * math.atan(tt * ((1 - e * math.sin(p)) / (1 + e * math.sin(p))) ** (e / 2))
    return math.degrees(p), math.degrees(math.atan2(dx, dy) / n + l0)


def pluto_release(v: str, want: set[str]) -> dict[str, dict]:
    out = {}
    with zipfile.ZipFile(HIST / "pluto" / f"{v}.zip") as z:
        for name in z.namelist():
            if not name.lower().endswith((".txt", ".csv")):
                continue
            with z.open(name) as fh:
                for r in csv.DictReader(io.TextIOWrapper(fh, "latin-1")):
                    b = str(r["BBL"]).split(".")[0].strip()
                    if b in want:
                        out[b] = {k.lower(): (x or "").strip() for k, x in r.items() if k}
    return out


def main():
    print("sales ...", flush=True)
    sales = xls_sales()
    print(f"  {len(sales)} sales over $100K:", dict(sorted(Counter(s["d"].year for s in sales).items())))
    pm = defaultdict(list)
    # universe_v2.permits keeps filings from 2016 on; here the same cached files are read from 2010 on
    for r in json.load(open(U.CACHE / "bis_nb_dm.json")):
        if str(r.get("withdrawal_flag") or "").strip() not in ("", "0", "N"):
            continue
        try:
            d = datetime.strptime(r["pre__filing_date"], "%m/%d/%Y").date()
            b = U.BORO_CODE[r["borough"].strip().upper()] + f"{int(r['block']):05d}{int(r['lot']):04d}"
        except (KeyError, ValueError, TypeError):
            continue
        if d.year >= 2010:
            pm[b].append((d, r["job_type"]))
    for r in json.load(open(U.CACHE / "dobnow_nb_dm.json")):
        if "withdraw" in str(r.get("filing_status") or "").lower() or not r.get("bbl") or not r.get("filing_date"):
            continue
        pm[str(r["bbl"]).split(".")[0]].append((date.fromisoformat(r["filing_date"][:10]), "NB" if r["job_type"] == "New Building" else "DM"))
    sid = lambda s: f"S-{s['d'].isoformat().replace('-', '')}-{s['bbl'][0]}-{int(s['price'])}"  # noqa: E731
    groups = defaultdict(dict)
    for s in sales:
        groups[sid(s)].setdefault(s["bbl"], s)
    hits = {}
    for k, g in groups.items():
        p = [x for b, s in g.items() for x in pm.get(b, []) if x[0] > s["d"]]
        if p:
            hits[k] = (g, p)
    print(f"  sales followed by an NB/DM filing: {len(hits)}", flush=True)
    want = {b for g, _ in hits.values() for b in g}
    plu = {v: pluto_release(v, want) for v in RELEASES}
    print("  lots found per release:", {v: len(x) for v, x in plu.items()}, "of", len(want), flush=True)
    now = {}
    blocks = {}
    for r in json.load(open(U.CACHE / "pluto_full.json")):
        b = str(r["bbl"]).split(".")[0]
        now[b] = r
        blocks.setdefault(b[:6], b)
    prof_rows = json.load(open(U.CACHE / "pluto_profile_rows.json"))
    prof_rows = prof_rows if isinstance(prof_rows, dict) else {str(r["bbl"]).split(".")[0]: r for r in prof_rows}
    by_block = {}
    zone_far = defaultdict(Counter)
    FARS = ("residfar", "commfar", "facilfar", "mnffar", "affresfar")
    for b, r in prof_rows.items():
        if r:
            by_block.setdefault(b[:6], r)
            zone_far[str(r.get("zonedist1") or "").upper()][tuple(str(r.get(k) or 0) for k in FARS)] += 1
    err = [hav_m(*ny_latlon(float(p["xcoord"]), float(p["ycoord"])), float(now[b]["latitude"]), float(now[b]["longitude"]))
           for b, p in list(plu["14v2"].items())[:3000] if b in now and p.get("xcoord") and float(p["xcoord"] or 0) > 0 and now[b].get("latitude")]
    print(f"  coordinate check against today's file: median {sorted(err)[len(err) // 2]:.1f} m")
    with psycopg.connect("postgresql:///lotwise") as cx:
        far = {r[0]: float(r[1]) for r in cx.execute("SELECT zoning_code, max_far_narrow FROM far_lookup WHERE max_far_narrow IS NOT NULL")}
        stations = cx.execute("SELECT lat, lon FROM subway_stations").fetchall()
        recent = cx.execute("SELECT primary_bbl, sale_date, price_per_bsf FROM dev_site_sales WHERE sale_year <= 2017 AND primary_bbl IS NOT NULL").fetchall()
        polys = nta_polygons()
        bbox = bboxes_of(polys)
        out, why = [], Counter()
        for k, (g, p) in hits.items():
            d = next(iter(g.values()))["d"]
            vs = RELEASES[d.year - 2010:d.year - 2010 + 2]
            lots = []
            for b, s in g.items():
                r = next((plu[v][b] for v in vs if b in plu[v]), None)
                z = str((r or {}).get("zonedist1") or "").upper().strip()
                land = s["land"] if s["land"] and s["land"] > 0 else num((r or {}).get("lotarea"))
                lots.append({"bbl": b, "r": r, "z": z, "land": land or 0, "far": far.get(z), "front": num((r or {}).get("lotfront")), "cls": s["cls"], "tax": s["tax"]})
            if any(x["r"] is None for x in lots):
                why["lot not in that year's file"] += 1
                continue
            if any(x["far"] is None or x["land"] <= 0 for x in lots):
                why["zoning or land SF not resolvable"] += 1
                continue
            m = max(lots, key=lambda x: x["land"])
            land, bsf = sum(x["land"] for x in lots), round(sum(x["land"] * x["far"] for x in lots))
            b, r = m["bbl"], m["r"]
            x, y = float(r.get("xcoord") or 0), float(r.get("ycoord") or 0)
            if x > 0 and y > 0:
                lat, lon = ny_latlon(x, y)
            elif b in now and now[b].get("latitude"):
                lat, lon = float(now[b]["latitude"]), float(now[b]["longitude"])
            else:
                why["no location"] += 1
                continue
            if bsf <= 0:
                why["no buildable SF"] += 1
                continue
            fam = "Mixed use (M/R)" if "/" in m["z"] else {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}.get(m["z"][:1], "Other/Unknown")
            price = next(iter(g.values()))["price"]
            out.append({"sale_id": k, "sale_date": d, "sale_year": d.year, "borough_name": BORO[b[0]], "nta_code": nta_for(polys, bbox, lon, lat), "primary_bbl": b,
                        "lots_in_sale": len(lots), "zonedist1": m["z"], "zoning_family": fam, "sale_price": price, "land_sf": land, "bsf": bsf,
                        "max_far": round(bsf / land, 2), "price_per_bsf": round(price / bsf, 2), "mih": "N", "usable_for_model": True, "ppbsf_outlier": False,
                        "subway_dist_m": round(min(hav_m(lat, lon, a, c) for a, c in stations)), "lat": lat, "lon": lon, "source": "dof_annualized_xls",
                        "lotfront": sum(q["front"] or 0 for q in lots) or None, "first_permit_date": min(q[0] for q in p),
                        "permit_types": ",".join(sorted({q[1] for q in p})), "bldgclass_at_sale": m["cls"], "tax_class_at_sale": m["tax"], "exclude_reason": None, "_r": r})
        print(f"  measured on that year's records: {len(out)}; left out: {dict(why)}", flush=True)
        # ---- the rules of clean_universe.py, over these sales plus 2016-17 so the 24 month windows are complete
        al = defaultdict(list)
        for r in out:
            al[r["primary_bbl"]].append((r["sale_date"], r["price_per_bsf"]))
        for b, d, q in recent:
            al[b].append((d, float(q or 0)))
        for r in out:
            c, b = r["bldgclass_at_sale"], r["primary_bbl"]
            w = [(d, q) for d, q in al[b] if abs((d - r["sale_date"]).days) <= 730]
            r["exclude_reason"] = ("condo_unit_class" if re.match(r"^R[0-9A-Z]", c) else "condo_lot" if 1001 <= int(b[6:]) <= 7599
                                   else "coop_resale" if JUNK.match(c) and len(w) >= 2
                                   else "repeat_resales" if len(w) >= 3 and r["price_per_bsf"] < .5 * max(q for _, q in w)
                                   else "same_day_split" if sum(d == r["sale_date"] for d, _ in w) >= 2 else None)
        out.sort(key=lambda r: r["sale_date"])
        for bo in BORO.values():
            ok = [r for r in out if r["borough_name"] == bo and not r["exclude_reason"]]
            for r in ok:
                near = [q["price_per_bsf"] for q in ok if 0 < (r["sale_date"] - q["sale_date"]).days <= 730]
                if near and r["price_per_bsf"] < .1 * statistics.median(near):
                    r["exclude_reason"] = "below_floor"
        for r in out:
            r["usable_for_model"] = r["exclude_reason"] is None
        print("  cleaning:", dict(Counter(r["exclude_reason"] or "kept" for r in out)))
        cx.execute("DROP TABLE IF EXISTS lot_profiles_hist")
        cx.execute("DROP TABLE IF EXISTS dev_site_sales_hist")
        cx.execute("CREATE TABLE dev_site_sales_hist (LIKE dev_site_sales INCLUDING DEFAULTS, PRIMARY KEY (sale_id))")
        cols = [c for c in out[0] if c != "_r"]
        with cx.cursor() as cur:
            cur.executemany(f"INSERT INTO dev_site_sales_hist ({','.join(cols)}) VALUES ({','.join('%(' + c + ')s' for c in cols)})", [{c: r[c] for c in cols} for r in out])
        cx.execute("CREATE TABLE lot_profiles_hist (sale_id text PRIMARY KEY REFERENCES dev_site_sales_hist(sale_id), vec real[] NOT NULL)")
        cx.commit()
        # ---- lot profile with that year's lot and zoning facts; facts old files lack (flood zones, transit zone) from today's record of the lot or its block
        print("profiles ...", flush=True)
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
                      "lotarea": num(h.get("lotarea")), "lotfront": num(h.get("lotfront")), "lotdepth": num(h.get("lotdepth")), "cd": str(h.get("cd") or "").strip()})
            return r["sale_id"], LP.vector(p)
        keep = [r for r in out if r["usable_for_model"]]
        with ThreadPoolExecutor(6) as ex:
            vec = list(ex.map(prof, keep))
        with cx.cursor() as cur:
            cur.executemany("INSERT INTO lot_profiles_hist VALUES (%s, %s)", vec)
        cx.commit()
        n = cx.execute("SELECT sale_year, count(*), percentile_cont(.5) WITHIN GROUP (ORDER BY price_per_bsf) FROM dev_site_sales_hist WHERE usable_for_model GROUP BY 1 ORDER BY 1").fetchall()
        print("usable by year (count, median $/BSF):", [(a, b, round(c)) for a, b, c in n], "total", sum(x[1] for x in n))


if __name__ == "__main__":
    main()
