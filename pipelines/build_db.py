"""Load real data into the Lotwise database. Runs on the Mac (heavy work stays off the e2-micro); the result
is shipped to the VM with pg_dump. Usage (from api/):

  .venv/bin/python ../pipelines/build_db.py --db postgresql:///lotwise_skeleton --acris-from 2026-01-01

Steps: reference data (FAR lookup, NTA 2020, subway stations, pedestrian counts) -> development-site sales
(batch 1, 2016-2025) -> comp features -> ACRIS review queues (index fields only, NEVER OCR) -> referral
partners (full NYS DOS registries + desk research file) -> market index -> seed (admins, placeholder multiples, settings)."""
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import httpx
import psycopg
from psycopg.types.json import Jsonb

APP = Path(__file__).resolve().parents[1]
ROOT = APP                                               # repo root (.env lives here)
BATCH1 = APP / "data" / "batch1"
sys.path.insert(0, str(APP))
from lotwise.auth import hash_password                   # noqa: E402

ENV = {}
for line in (open(ROOT / ".env") if (ROOT / ".env").exists() else []):   # optional: copy .env.example to .env
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        ENV[k.strip()] = v.strip().strip('"').strip("'")
H = {"X-App-Token": ENV.get("SOCRATA_APP_TOKEN", "")}
http = httpx.Client(timeout=120, headers=H)


def soql(domain: str, ds: str, params: dict) -> list[dict]:
    out, offset = [], 0
    while True:
        p = {**params, "$limit": params.get("$limit", 5000), "$offset": offset}
        rows = http.get(f"https://{domain}/resource/{ds}.json", params=p).raise_for_status().json()
        out += rows
        if len(rows) < p["$limit"] or "$group" in params:
            return out
        offset += p["$limit"]


def num(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def hav_m(a, b, c, d):
    p = math.pi / 180
    x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(x))


# ---------------------------------------------------------------- reference
def load_reference(cx):
    print("far_lookup ...", flush=True)
    cx.execute("TRUNCATE far_lookup")
    with open(APP / "data" / "reference" / "zoning_far_lookup.csv") as f:
        cols = ["zoning_code", "table_kind", "residential_equivalent", "resid_far_narrow", "resid_far_wide", "wide_narrow_differs",
                "qah_far_narrow", "qah_far_wide", "commercial_far", "manufacturing_far", "max_far_narrow", "max_far_use",
                "max_far_qah_narrow"]
        for r in csv.DictReader(f):
            cx.execute(f"INSERT INTO far_lookup ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))})",
                       [r.get(c) or None for c in cols])
    print("nta_2020 ...", flush=True)
    for r in soql("data.cityofnewyork.us", "9nt8-h7nd", {"$select": "nta2020,ntaname,boroname"}):
        cx.execute("""INSERT INTO nta_2020 (nta_code, nta_name, borough) VALUES (%s,%s,%s)
                      ON CONFLICT (nta_code) DO UPDATE SET nta_name = EXCLUDED.nta_name, borough = EXCLUDED.borough""",
                   (r["nta2020"], r["ntaname"], r["boroname"]))
    print("subway_stations ...", flush=True)
    cx.execute("TRUNCATE subway_stations")
    for r in soql("data.ny.gov", "39hk-dx4f", {"$select": "station_id,stop_name,daytime_routes,gtfs_latitude,gtfs_longitude"}):
        cx.execute("INSERT INTO subway_stations VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                   (r["station_id"], r["stop_name"], r.get("daytime_routes"), num(r["gtfs_latitude"]), num(r["gtfs_longitude"])))
    print("ped_counts (cqsj-cfgu) ...", flush=True)
    cx.execute("TRUNCATE ped_counts")
    rows = soql("data.cityofnewyork.us", "cqsj-cfgu", {})
    for i, r in enumerate(rows):
        geom = r.get("the_geom") or {}
        coords = geom.get("coordinates") if isinstance(geom, dict) else None
        if not coords:
            continue
        lon, lat = coords if isinstance(coords[0], (int, float)) else coords[0]
        # columns look like may_21_am / sept_18_md / oct25_pm: year = the two digits after the month
        by_year = {}
        for k, v in r.items():
            m = re.match(r"(may|jun|sept|oct)_?(\d{2})_", k)
            if m and num(v) is not None:
                by_year.setdefault(int(m.group(2)), []).append(num(v))
        if not by_year:
            continue
        yr = max(by_year)
        cx.execute("INSERT INTO ped_counts VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                   (r.get("loc") or r.get("objectid") or str(i), f'{r.get("street_nam", "")} ({r.get("from_stree", "")} - {r.get("to_street", "")})', r.get("borough"),
                    lat, lon, round(sum(by_year[yr]) / len(by_year[yr])), f"20{yr:02d}"))
    for t in ("far_lookup", "nta_2020", "subway_stations", "ped_counts"):
        print(f"  {t}: {cx.execute(f'SELECT count(*) FROM {t}').fetchone()[0]}")


# ---------------------------------------------------------------- comps
def load_sales(cx):
    print("dev_site_sales (batch 1, 2016-2025) ...", flush=True)
    cx.execute("TRUNCATE dev_site_sales CASCADE")
    with open(BATCH1 / "dev_site_sales.csv") as f:
        for r in csv.DictReader(f):
            cx.execute("""INSERT INTO dev_site_sales (sale_id, sale_date, sale_year, borough_name, nta_code, primary_bbl, lots_in_sale,
                            zonedist1, zoning_family, sale_price, land_sf, bsf, max_far, price_per_bsf, price_per_land_sf, bsf_qah,
                            price_per_bsf_qah, mih, usable_for_model, ppbsf_outlier, subway_dist_m, dob_nb_filings, lat, lon)
                          VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                       (r["sale_id"], r["sale_date"], int(float(r["sale_year"])), r["borough_name"], r.get("nta") or None,
                        r["primary_bbl"].split(".")[0], int(float(r["lots_in_sale"])), r["zonedist1"] or None, r["zoning_family"],
                        num(r["sale_price"]), num(r["land_sf"]), num(r["bsf"]), num(r["max_far"]), num(r["price_per_bsf"]),
                        num(r["price_per_land_sf"]), num(r.get("bsf_qah")), num(r.get("price_per_bsf_qah")), r.get("mih") or None,
                        r["usable_for_model"] == "Y", r["ppbsf_outlier"] == "Y", num(r["subway_dist_m"]),
                        int(float(r["dob_nb_filings"] or 0)), num(r["latitude"]), num(r["longitude"])))
    print("comp_features (nearest pedestrian count) ...", flush=True)
    peds = cx.execute("SELECT lat, lon, latest_count FROM ped_counts").fetchall()
    for sid, lat, lon in cx.execute("SELECT sale_id, lat, lon FROM dev_site_sales WHERE lat IS NOT NULL").fetchall():
        best = min(((hav_m(lat, lon, p[0], p[1]), p[2]) for p in peds), default=(None, None))
        cx.execute("INSERT INTO comp_features (sale_id, ped_count, ped_dist_m) VALUES (%s,%s,%s)",
                   (sid, best[1], round(best[0]) if best[0] is not None else None))
    print(f"  sales: {cx.execute('SELECT count(*) FROM dev_site_sales').fetchone()[0]}")


# ---------------------------------------------------------------- ACRIS review queues (no OCR, ever)
def load_acris(cx, date_from: str):
    queues = {"ground_lease": ("LEAS", "MLEA"), "air_rights": ("DEVR", "AIRRIGHT")}
    for queue, types in queues.items():
        print(f"acris_review {queue} {types} since {date_from} ...", flush=True)
        tl = ",".join(f"'{t}'" for t in types)
        master = soql("data.cityofnewyork.us", "bnx9-e6tj", {
            "$select": "document_id,doc_type,document_date,recorded_datetime,document_amt",
            "$where": f"doc_type in({tl}) AND document_date >= '{date_from}T00:00:00'", "$order": "document_date DESC"})
        ids = [m["document_id"] for m in master]
        legals, parties, remarks = {}, {}, {}
        for i in range(0, len(ids), 150):
            chunk = ",".join(f"'{d}'" for d in ids[i:i + 150])
            for r in soql("data.cityofnewyork.us", "8h5j-fqxa", {
                    "$select": "document_id,borough,block,lot,street_number,street_name,unit,air_rights,property_type,partial_lot",
                    "$where": f"document_id in({chunk})"}):
                legals.setdefault(r["document_id"], []).append(r)
            for r in soql("data.cityofnewyork.us", "636b-3b5g", {"$select": "document_id,party_type,name",
                                                                 "$where": f"document_id in({chunk})"}):
                parties.setdefault(r["document_id"], []).append({"type": r.get("party_type"), "name": r.get("name")})
            for r in soql("data.cityofnewyork.us", "9p4w-7npp", {"$select": "document_id,remark_text",
                                                                 "$where": f"document_id in({chunk})"}):
                remarks.setdefault(r["document_id"], []).append(r.get("remark_text") or "")
        for m in master:
            d = m["document_id"]
            lg = legals.get(d, [])
            bbls = sorted({f"{l['borough']}{int(l['block']):05d}{int(l['lot']):04d}" for l in lg if l.get("block") and l.get("lot")})
            addrs = sorted({f"{l.get('street_number', '')} {l.get('street_name', '')}".strip() for l in lg if l.get("street_name")})
            cx.execute("""INSERT INTO acris_review (document_id, queue, doc_type, document_date, recorded_date, amount, bbls, addresses,
                            air_rights_flag, parties, remarks, detail_url, image_url)
                          VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                          ON CONFLICT (document_id) DO UPDATE SET parties = EXCLUDED.parties, remarks = EXCLUDED.remarks,
                            bbls = EXCLUDED.bbls, addresses = EXCLUDED.addresses""",
                       (d, queue, m["doc_type"], (m.get("document_date") or "")[:10] or None, (m.get("recorded_datetime") or "")[:10] or None,
                        num(m.get("document_amt")), bbls, addrs, any(l.get("air_rights") == "Y" for l in lg),
                        Jsonb(parties.get(d, [])), " | ".join(x for x in remarks.get(d, []) if x) or None,
                        f"https://a836-acris.nyc.gov/DS/DocumentSearch/DocumentDetail?doc_id={d}",
                        f"https://a836-acris.nyc.gov/DS/DocumentSearch/DocumentImageView?doc_id={d}"))
        print(f"  {queue}: {len(master)} documents")


# ---------------------------------------------------------------- partners
def load_partners(cx, research_file: Path | None):
    print("partners ...", flush=True)
    cx.execute("DELETE FROM partners WHERE source = 'desk_research'")
    if research_file and research_file.exists():
        for p in json.load(open(research_file)):
            cx.execute("""INSERT INTO partners (partner_type, name, firm, boroughs, specialties, website, phone, email, license_number,
                            source, source_url, notes) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'desk_research',%s,%s)""",
                       (p["partner_type"], p.get("name"), p.get("firm"), p.get("boroughs") or [], p.get("specialties"),
                        p.get("website"), p.get("phone"), p.get("email"), p.get("license_number"), p.get("source_url"),
                        p.get("notes")))
    print(f"  partners: {cx.execute('SELECT count(*) FROM partners').fetchone()[0]}")


# ---------------------------------------------------------------- licensees (full NYS DOS registries, NYC only)
NYC_COUNTIES = {"NEW YORK": "Manhattan", "KINGS": "Brooklyn", "QUEENS": "Queens", "BRONX": "Bronx", "RICHMOND": "Staten Island"}


def load_licensees(cx):
    """Every active NYC real estate broker and certified-general appraiser, plus every NY-licensed appraisal management
    company. These are the referral universe; the matcher ranks them, desk research adds specialties/deal history."""
    print("licensees (NYS DOS) ...", flush=True)
    cx.execute("DELETE FROM partners WHERE source = 'nys_dos'")
    cl = ",".join(f"'{c}'" for c in NYC_COUNTIES)
    n = 0
    for r in soql("data.ny.gov", "9twf-9yig", {"$where": f"county in({cl}) AND license_type like '%BROKER%' "
                                                          "AND license_expiration_date >= '2026-01-01T00:00:00'"}):
        cx.execute("""INSERT INTO partners (partner_type, name, firm, license_type, license_number, license_active, county, boroughs,
                        source, source_url, notes) VALUES ('listing_broker',%s,%s,%s,%s,true,%s,%s,'nys_dos',%s,%s)""",
                   (r.get("license_holder_name"), r.get("business_name"), r.get("license_type"), r.get("license_number"),
                    r["county"], [NYC_COUNTIES[r["county"]]], "https://data.ny.gov/d/9twf-9yig",
                    ", ".join(x for x in (r.get("business_address_1"), r.get("business_city"), r.get("business_zip")) if x)))
        n += 1
    for r in soql("data.ny.gov", "3nr4-s9yt", {"$where": f"county in({cl}) AND license_type like '%GENERAL%' "
                                                          "AND exp_date >= '2026-01-01T00:00:00'"}):
        cx.execute("""INSERT INTO partners (partner_type, name, firm, license_type, license_number, license_active, county, boroughs,
                        source, source_url, notes) VALUES ('appraiser',%s,%s,%s,%s,true,%s,%s,'nys_dos',%s,%s)""",
                   (r.get("applicant_name"), r.get("prin_bus_name"), r.get("license_type"), r.get("uid"), r["county"],
                    [NYC_COUNTIES[r["county"]]], "https://data.ny.gov/d/3nr4-s9yt",
                    ", ".join(x for x in (r.get("prin_bus_addr1"), r.get("business_city"), r.get("zip_code")) if x)))
        n += 1
    for r in soql("data.ny.gov", "7ttn-4nwr", {"$where": "license_expiration_date >= '2026-01-01T00:00:00'"}):
        who = " ".join(x for x in (r.get("first_name_of_designated"), r.get("last_name_of_designated")) if x)
        cx.execute("""INSERT INTO partners (partner_type, name, firm, license_type, license_number, license_active, county, boroughs,
                        source, source_url, notes) VALUES ('valuation_firm',%s,%s,'APPRAISAL MANAGEMENT COMPANY',%s,true,%s,%s,
                        'nys_dos',%s,%s)""",
                   (who or None, r.get("business_name"), r.get("license_number"), None, list(NYC_COUNTIES.values()),
                    "https://data.ny.gov/d/7ttn-4nwr",
                    ", ".join(x for x in (r.get("business_address_1"), r.get("business_city"), r.get("business_state")) if x)))
        n += 1
    print(f"  licensees: {n}")


# ---------------------------------------------------------------- market index (trend chart + forecast training input)
def load_market_index(cx):
    print("market_index ...", flush=True)
    cx.execute("DELETE FROM market_index")
    for area_sql in ("borough_name", "'NYC'", "nta_code"):
        for period_sql in ("sale_year::text", "sale_year || 'Q' || extract(quarter FROM sale_date)"):
            cx.execute(f"""INSERT INTO market_index (area, period, median_ppbsf, n_sales)
                           SELECT {area_sql}, {period_sql}, percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_bsf), count(*)
                           FROM dev_site_sales WHERE usable_for_model AND NOT ppbsf_outlier AND {area_sql} IS NOT NULL
                           GROUP BY 1, 2 ON CONFLICT DO NOTHING""")
    print(f"  market_index rows: {cx.execute('SELECT count(*) FROM market_index').fetchone()[0]}")


# ---------------------------------------------------------------- seed
def seed(cx):
    print("seed admins / placeholders / settings ...", flush=True)
    for u in [x for x in ENV.get("LOTWISE_SEED_ADMINS", "").split(",") if x]:   # admin usernames from .env, none by default
        cx.execute("""INSERT INTO users (username, full_name, role, password_hash) VALUES (%s,%s,'admin',%s)
                      ON CONFLICT (username) DO NOTHING""", (u, u.capitalize(), hash_password(ENV["LOTWISE_SEED_ADMIN_PASSWORD"])))
    cx.execute("""INSERT INTO nta_multiples (nta_code, multiple, is_placeholder, notes)
                  SELECT nta_code, 1.0, true, 'placeholder until calibrated' FROM nta_2020 ON CONFLICT DO NOTHING""")
    for s in ("fee", "ground_lease", "air_rights"):
        cx.execute("""INSERT INTO structure_factors (structure, factor, is_placeholder, notes)
                      VALUES (%s, 1.0, true, 'placeholder until calibrated') ON CONFLICT DO NOTHING""", (s,))
    defaults = {
        "comp_selection": {"top_k": 8, "min_candidates": 30, "max_years_back": 10},
        "structure_sway": {"max_years": 3, "max_km": 1.5, "weight_per_comp": 0.1, "max_total_sway": 0.15},
        "use_case_default": {"use_cases": ["multifamily"], "note": "MVP placeholder until preset rules are defined"},
        "fundamental": {"rents_are": "annual net rent ($/yr)", "range_pct": 0.10},
    }
    for k, v in defaults.items():
        cx.execute("INSERT INTO settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING", (k, Jsonb(v)))
    for name, ver, kind, note in (("comp_ranker", "baseline-similarity-v1", "baseline", "Replace with trained CatBoost ranker"),
                                  ("referral_matcher", "rules-v1", "baseline", "Replace with trained matcher"),
                                  ("price_forecast", "none", "placeholder", "Hybrid LSTM + linreg + formula, after training")):
        cx.execute("""INSERT INTO model_registry (name, version, kind, notes) VALUES (%s,%s,%s,%s)
                      ON CONFLICT (name) DO NOTHING""", (name, ver, kind, note))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--acris-from", default="2026-01-01")
    ap.add_argument("--partners-file", default=str(APP / "data" / "partners_research.json"))
    ap.add_argument("--steps", default="reference,sales,acris,licensees,partners,market,seed")
    a = ap.parse_args()
    with psycopg.connect(a.db, autocommit=True) as cx:
        steps = a.steps.split(",")
        if "reference" in steps: load_reference(cx)
        if "sales" in steps: load_sales(cx)
        if "acris" in steps: load_acris(cx, a.acris_from)
        if "licensees" in steps: load_licensees(cx)
        if "partners" in steps: load_partners(cx, Path(a.partners_file))
        if "market" in steps: load_market_index(cx)
        if "seed" in steps: seed(cx)
    print("done")
