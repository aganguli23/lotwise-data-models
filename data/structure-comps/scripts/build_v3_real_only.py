"""Structure comps v3 (2026-11-23 download): REAL comps only.

Keeps every real row of v2 as it was (108 rows, decisions unchanged), drops the 214 synthetic rows, and adds the new
Manhattan ground leases judged doc by doc from the updated ACRIS download (judgments_v3.json: [class, annual rent, note]).
New rows go through the same audit rules as audit_real_comps.py (assignments, subleases, terminations, condo units,
non-market and related-party deals, building-value leases, public landlords, amendments, no price, and considerations too
small for the whole lot). Lot fields come from PLUTO + the Lotwise FAR lookup, the same way the app resolves a subject lot.

usage (from lotwise/final/api, needs the local lotwise DB for the FAR lookup and subway stations):
  .venv/bin/python ../../data-structure-comps/scripts/build_v3_real_only.py
"""
import json
import re
import time
import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "final" / "api"))
from lotwise import db, property_lookup as PL  # noqa: E402
from lotwise.config import SOCRATA_APP_TOKEN  # noqa: E402
import httpx  # noqa: E402

db.pool.open()
V2 = json.load(open(HERE / "lotwise_structure_comps_manhattan.json"))
J = json.load(open(HERE / "judgments_v3.json"))
OLD_IDS = {c["source_doc_id"] for c in V2["comps"]} | {c["source_doc_id"] for c in V2["excluded_real"]}


def soql(ds, where):
    out, off = [], 0
    while True:
        for attempt in range(5):   # Socrata sometimes answers 503 under load
            try:
                r = httpx.get(f"https://data.cityofnewyork.us/resource/{ds}.json", params={"$where": where, "$limit": 5000, "$offset": off},
                              headers={"X-App-Token": SOCRATA_APP_TOKEN}, timeout=120).raise_for_status().json()
                break
            except httpx.HTTPError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        out += r
        if len(r) < 5000:
            return out
        off += 5000


ids = sorted(d for d, v in J.items() if v[0] in ("GL", "GLL") and d not in OLD_IDS)
M, L, P = {}, {}, {}
for i in range(0, len(ids), 80):
    ch = ",".join(f"'{x}'" for x in ids[i:i + 80])
    for r in soql("bnx9-e6tj", f"document_id in ({ch})"):
        M[r["document_id"]] = r
    for r in soql("8h5j-fqxa", f"document_id in ({ch})"):
        L.setdefault(r["document_id"], []).append(r)
    for r in soql("636b-3b5g", f"document_id in ({ch})"):
        P.setdefault(r["document_id"], []).append(r)

# ---------------------------------------------------------------- audit rules (mirror audit_real_comps.gl_decision)
NONMARKET = r"HOUSING AUTHORITY|PACT|CROWN CASTLE|TOWERS|CHILDREN'S ZONE|HOUSING DEVELOPMENT FUND"
AFFILIATED = r"PACT|HDFC|HDC affiliate|affiliated|Friends Seminary|Port Authority|Pier 57|Cornell Tech|companion"
# implied yr-1 rent under 0.5% of the lot's land value on the v2 fee surface (dry run of the full audit on 2026-11-23)
TOO_SMALL = {"2020122900888005", "2017090501019001", "2018042300429003", "2016041800289002", "2017070500892001", "2020052600308004"}
AFR_LT = {2015: 2.3, 2016: 2.3, 2017: 2.7, 2018: 3.0, 2019: 2.8, 2020: 1.4, 2021: 2.0, 2022: 3.0, 2023: 4.2, 2024: 4.6, 2025: 4.8, 2026: 4.7}


def decision(d, cls, note, price, rent, parties, unit):
    if "assignment" in note.lower():
        return "exclude", "assignment of an existing leasehold (leasehold/building sale price, not ground value)", ""
    if re.search(NONMARKET, parties):
        return "exclude", "non-market: NYCHA PACT/RAD, HDFC, telecom tower or nonprofit lease", ""
    if "(sublease)" in note:
        return "exclude", "sublease (a leasehold sandwich position, not the ground owner's lease)", ""
    if re.search(AFFILIATED, note):
        return "exclude", "non-market or related-party lease (affordable housing, campus, pier or affiliated parties)", ""
    if re.search(r"building value|improved property", note, re.I):
        return "exclude", "lease of an existing building; the consideration is building value, not ground value", ""
    if unit or cls == "GLL":
        return "exclude", "lease of a condo unit / office unit (space lease), not land", ""
    if not price and not rent:
        return "exclude", "no consideration and no rent stated; keep only as location evidence", ""
    if d in TOO_SMALL:
        return "exclude", "consideration too small for the whole lot (implied yr-1 rent under 0.5% of land value): partial lot, amendment fee or partial payment", ""
    if "(public landlord)" in note:
        return "include_modified", "public landlord lease", "public landlord bucket"
    if re.search(r"amend|extension|extended|modification", note, re.I):
        return "include_modified", "amended / extended lease with consideration", "adjust for remaining term"
    return "include", "new long-term ground lease of the whole lot between private parties", ""


def term_years(note, year):
    m = re.search(r"(?:to|through|until)\s+(20\d{2}|21\d{2})", note)
    if m:
        return int(m.group(1)) - year, "expiration in review note"
    m = re.search(r"(\d{2,3})-yr", note)
    if m:
        return int(m.group(1)), "term in review note"
    return 99, "assumed 99 (term not found)"


def implied_r0(pv, year, n, g):
    d = 1.10 * AFR_LT.get(year, 4.0) / 100
    return pv / n if abs(d - g) < 1e-9 else pv * (d - g) / (1 - ((1 + g) / (1 + d)) ** n)


def retry(fn, *a):
    for attempt in range(6):
        try:
            return fn(*a)
        except httpx.HTTPError:
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


def lot_fields(bbls):
    best = None
    for b in bbls:
        p = retry(PL.pluto, b)
        if p and (best is None or float(p.get("lotarea") or 0) > float(best[1].get("lotarea") or 0)):
            best = (b, p)
    how = "direct"
    if not best:   # the lot became a condo after the deal: use the block's condo billing lot (as the v2 build did)
        blk = bbls[0][:6]
        rows = retry(lambda: httpx.get("https://data.cityofnewyork.us/resource/64uk-42ks.json",
                                       params={"$where": f"bbl between '{blk}7501' and '{blk}7599'", "$limit": 50},
                                       headers={"X-App-Token": SOCRATA_APP_TOKEN}, timeout=60).raise_for_status().json())
        rows = [r for r in rows if r.get("lotarea")]
        if not rows:
            return {}
        p = max(rows, key=lambda r: float(r["lotarea"]))
        best, how = (str(int(float(p["bbl"]))), p), "condo_unit_to_billing_lot"
    b, p = best
    f = lambda k: float(p[k]) if p.get(k) not in (None, "") else None  # noqa: E731
    lat, lon = f("latitude"), f("longitude")
    far = PL.far_for(p.get("zonedist1")) or {}
    pluto_max = max([x for x in (f("residfar"), f("commfar"), f("facilfar")) if x] or [0]) or None
    max_far = float(far["max_far_narrow"]) if far.get("max_far_narrow") else pluto_max
    src = "lotwise_far_lookup" if far.get("max_far_narrow") else "pluto_fallback"
    if not max_far and f("builtfar"):
        max_far, src = f("builtfar"), "builtfar_proxy"
    lot = f("lotarea")
    bsf = round(lot * max_far) if lot and max_far else None
    nta = retry(PL.nta_for_point, lat, lon) if lat else None
    return {"primary_bbl": b, "address": p.get("address"), "lat": lat, "lon": lon, "zonedist1": p.get("zonedist1"),
            "land_sf": lot, "max_far": max_far, "far_source": src, "bsf": bsf, "bldgarea": f("bldgarea"), "builtfar": f("builtfar"),
            "unused_bsf": max(0, bsf - (f("bldgarea") or 0)) if bsf else None, "owner_name": p.get("ownername"),
            "nta_code": (nta or {}).get("nta_code"), "nta_name": (nta or {}).get("nta_name"),
            "subway_dist_m": PL.nearest_subway_m(lat, lon) if lat else None, "mih": "N", "condo_unit_mapping": how}


new_in, new_ex = [], []
for d in ids:
    cls, rent, note = J[d]
    m = M.get(d, {})
    lg = L.get(d, [])
    bbls = list(dict.fromkeys(f"{l['borough']}{int(l['block']):05d}{int(l['lot']):04d}" for l in lg if l.get("block")))
    if not bbls or not bbls[0].startswith("1"):
        continue
    unit = any(1001 <= int(b[-4:]) <= 6999 for b in bbls)
    names = [p for p in P.get(d, [])]
    parties = " ".join(p["name"] for p in names).upper()
    amt = float(m.get("document_amt") or 0)
    price = amt if amt >= 10000 else None
    dd = (m.get("document_date") or m.get("recorded_datetime") or "")[:10]
    year = int(dd[:4]) if dd else 2026
    dec, reason, mod = decision(d, cls, note, price, rent, parties, unit)
    rec = {"comp_id": f"GL-{d}", "sale_id": f"GL-{d}", "structure": "ground_lease", "is_synthetic": False, "source": "acris_ocr",
           "verified": True, "tier": cls, "review": "manual", "decision": dec, "reason": reason, "modification": mod,
           "grantor_lessor": "; ".join(p["name"] for p in names if p.get("party_type") == "1")[:120],
           "grantee_lessee": "; ".join(p["name"] for p in names if p.get("party_type") == "2")[:120],
           "source_doc_id": d, "crfn": m.get("crfn"), "doc_type": m.get("doc_type"), "deal_date": dd, "deal_year": year,
           "borough_name": "Manhattan", "all_bbls": ";".join(bbls), "lots_in_deal": len(bbls), "gl_class": cls,
           "lease_event": "amendment/extension" if mod == "adjust for remaining term" else "new/memorandum",
           "leased_premises": "condo unit(s)" if unit else "entire lot", "price": price, "stated_annual_rent": rent,
           "notes": note}
    if dec == "exclude":
        new_ex.append(rec)
        continue
    rec.update(lot_fields(bbls))
    n, src = term_years(note, year)
    rec.update({"pv_term_years": n, "pv_term_source": src, "pv_discount_rate_assumed": round(1.10 * AFR_LT.get(year, 4.0) / 100, 4)})
    r0 = round(implied_r0(price, year, n, 0.0)) if price else None
    rec["implied_yr1_rent_flat"] = r0 if r0 else rent
    rec["implied_yr1_rent_2pct_bumps"] = round(implied_r0(price, year, n, 0.02)) if price else None
    rec["fit_weight"] = 0.25 if "bucket" in mod else (1.0 if dec == "include" else 0.5)
    rec["comp_metric_value"] = rec["implied_yr1_rent_flat"]
    rec["comp_metric_sf"] = rec.get("bsf")
    v, s = rec["comp_metric_value"], rec["comp_metric_sf"]
    rec["comp_metric_per_bsf"] = rec["price_per_sf"] = rec["price_per_bsf"] = round(v / s, 4) if v and s else None
    rec["sf"] = s
    rec["consideration_per_bsf"] = round(price / s, 2) if price and s else None
    rec["comp_usable"] = bool(rec["comp_metric_per_bsf"])
    if rec.get("condo_unit_mapping") == "condo_unit_to_billing_lot":
        if (rec.get("bsf") or 0) > 1_000_000:   # billing lot of a whole mega-site (e.g. Manhattan West): BSF says nothing about this lease
            rec.update({"decision": "exclude", "reason": "condo billing lot covers a far larger site; BSF unreliable"})
            new_ex.append(rec)
            continue
        if rec["decision"] == "include":
            rec.update({"decision": "include_modified", "fit_weight": 0.5,
                        "modification": "BSF from the condo billing lot; verify the land area covered"})
    if not rec.get("nta_code") or not rec["comp_usable"]:
        rec.update({"decision": "exclude", "reason": "lot not resolvable in PLUTO / NTA (no BSF)"})
        new_ex.append(rec)
        continue
    new_in.append(rec)

# ---------------------------------------------------------------- assemble v3 (real only)
real = [c for c in V2["comps"] if not c["is_synthetic"]]
comps = real + new_in
excluded = V2["excluded_real"] + [{k: r.get(k) for k in V2["excluded_real"][0]} for r in new_ex]
old_rows = {r["source_ref"]: r for r in V2["structure_comps_rows"]}
rows = []
for c in comps:
    if c["comp_id"] in old_rows:
        rows.append(old_rows[c["comp_id"]])
        continue
    rows.append({"structure": c["structure"], "source": "acris_review", "source_ref": c["comp_id"], "bbl": c["primary_bbl"],
                 "address": c["address"], "nta_code": c["nta_code"], "deal_date": c["deal_date"], "price": c["comp_metric_value"],
                 "sf": c["comp_metric_sf"], "price_per_sf": c["comp_metric_per_bsf"], "implied_multiple": None, "verified": True,
                 "verified_by": "ocr-review", "lat": c["lat"], "lon": c["lon"],
                 "notes": "GL price = implied yr-1 rent, sf = lot BSF. " + (c["notes"] or "")})
meta = dict(V2["meta"])
meta.update({"title": "Lotwise structure comps: Manhattan ground leases and air rights (real OCR-verified deals only, v3)",
             "built": date.today().isoformat(), "real_rows": len(comps), "synthetic_rows": 0,
             "v3_note": "Synthetic comps removed. New ground leases added from the 2026-11-23 ACRIS download (judgments_v3.json)."})
out = {"meta": meta, "data_dictionary": V2["data_dictionary"], "comps": comps, "excluded_real": excluded,
       "structure_comps_rows": rows, "nta_summary": V2["nta_summary"], "nta_adjacency": V2["nta_adjacency"],
       "benchmarks": V2["benchmarks"]}
(HERE / "lotwise_structure_comps_manhattan.json").write_text(json.dumps(out, indent=1, default=str))
with pd.ExcelWriter(HERE / "Lotwise_Structure_Comps_Manhattan.xlsx") as xw:
    pd.DataFrame([{"field": k, "value": v} for k, v in meta.items()]).to_excel(xw, sheet_name="README_Key", index=False)
    pd.DataFrame(comps).to_excel(xw, sheet_name="Structure_Comps", index=False)
    pd.DataFrame([c for c in comps if c["structure"] == "air_rights"]).to_excel(xw, sheet_name="Air_Rights", index=False)
    pd.DataFrame([c for c in comps if c["structure"] == "ground_lease"]).to_excel(xw, sheet_name="Ground_Leases", index=False)
    pd.DataFrame(rows).to_excel(xw, sheet_name="DB_structure_comps", index=False)
    pd.DataFrame(excluded).to_excel(xw, sheet_name="Excluded_Real", index=False)
from collections import Counter  # noqa: E402
print("kept", Counter(c["structure"] for c in comps), "| new GL kept", len(new_in), "| new excluded", len(new_ex),
      Counter(r["reason"][:60] for r in new_ex).most_common(8))
