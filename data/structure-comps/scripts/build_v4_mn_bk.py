"""Structure comps v4 (2026-12-02): Manhattan + Brooklyn, real deals only.

Keeps every v3 Manhattan row as it was (161 rows, decisions unchanged) and adds the Brooklyn ground leases and air rights
transfers from the ACRIS Files Batch 2 download (Brooklyn PDFs.xlsx, documents dated 2022 on). Every Brooklyn document with
a dollar amount was read and judged (brooklyn/judgments_bk.json). The $0 ones were scanned for a stated rent (none had one),
so they stay out like the Manhattan $0 leases.

Same audit rules as v3 (assignments, subleases, terminations, condo and space leases, non-market and related-party deals,
building-value leases, public landlords, amendments, no price, considerations too small for the whole lot) plus the v2 air
rights rules (no SF stated, under 500 SF, SF derived from the lot, non-profit or utility sellers). The "too small" and
"implausible $/SF" checks use the app's own engine: the fee $/BSF of the lot as of the deal date (5 fee comps, 2 years,
own lot excluded), so they are measured on the same base calibration uses.

usage (from lotwise/final/api, needs the local lotwise DB):
  .venv/bin/python ../../data-structure-comps/scripts/build_v4_mn_bk.py
"""
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "final" / "api"))
from lotwise import db, property_lookup as PL  # noqa: E402
from lotwise.calibrate_v2 import subject_from_comp  # noqa: E402
from lotwise.config import SOCRATA_APP_TOKEN  # noqa: E402
from lotwise.engines import devsite  # noqa: E402

db.pool.open()
V3 = json.load(open(HERE / "lotwise_structure_comps_manhattan.json"))
J = json.load(open(HERE / "brooklyn" / "judgments_bk.json"))
API = json.load(open(HERE / "brooklyn" / "acris_api_bk.json"))
M, L, P = API["master"], API["legals"], API["parties"]

NONMARKET = r"HOUSING AUTHORITY|PACT|CROWN CASTLE|TOWERS|CHILDREN'S ZONE|HOUSING DEVELOPMENT FUND|HOUSING DEVELOP"
AFFILIATED = r"PACT|HDFC|HDC affiliate|affiliated|companion"
AFR_LT = {2022: 3.0, 2023: 4.2, 2024: 4.6, 2025: 4.8, 2026: 4.7}
NONPROFIT_SELLER = r"CHURCH|EPISCOPAL|TABERNACLE|CONGREGATION|VERIZON|HOUSING AUTHORIT|HDFC|HOUSING DEVELOPMENT"


def retry(fn, *a):
    for attempt in range(6):
        try:
            return fn(*a)
        except httpx.HTTPError:
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


def bbl_list(d):
    return list(dict.fromkeys(f"{l['borough']}{int(l['block']):05d}{int(l['lot']):04d}" for l in L.get(d, []) if l.get("block")))


def lot_fields_one(b, p, how="direct"):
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


def gl_lot_fields(bbls):
    """Ground lease: the lots together (the lease covers all of them). Location, zoning and NTA from the largest lot."""
    found = [(b, p) for b in bbls if (p := retry(PL.pluto, b))]
    if not found:   # the lot became a condo after the deal: the block's condo billing lot (as v2 and v3 did)
        blk = bbls[0][:6]
        rows = retry(lambda: httpx.get("https://data.cityofnewyork.us/resource/64uk-42ks.json",
                                       params={"$where": f"bbl between '{blk}7501' and '{blk}7599'", "$limit": 50},
                                       headers={"X-App-Token": SOCRATA_APP_TOKEN}, timeout=60).raise_for_status().json())
        rows = [r for r in rows if r.get("lotarea")]
        if not rows:
            return {}
        p = max(rows, key=lambda r: float(r["lotarea"]))
        return lot_fields_one(str(int(float(p["bbl"]))), p, "condo_unit_to_billing_lot")
    b, p = max(found, key=lambda x: float(x[1].get("lotarea") or 0))
    out = lot_fields_one(b, p)
    if len(found) > 1:   # sum BSF and land over every lot in the lease
        parts = [lot_fields_one(bb, pp) if bb != b else out for bb, pp in found]
        out["land_sf"] = sum(x["land_sf"] or 0 for x in parts) or out["land_sf"]
        out["bsf"] = sum(x["bsf"] or 0 for x in parts) or out["bsf"]
        out["bldgarea"] = sum(x["bldgarea"] or 0 for x in parts)
        out["unused_bsf"] = max(0, out["bsf"] - out["bldgarea"]) if out["bsf"] else None
        out["lots_resolved"] = len(found)
    return out


def ar_lot_fields(d, bbls):
    """Air rights: the granting (owner) lot. Match the party-one names to the PLUTO owner; else the lot with the most
    unused BSF (as the v2 tier-B rule did)."""
    clean = lambda s: re.sub(r"[^A-Z0-9 ]", "", (s or "").upper())  # noqa: E731
    p1 = [clean(x["name"]) for x in P.get(d, []) if x["party_type"] == "1"]
    p2 = [clean(x["name"]) for x in P.get(d, []) if x["party_type"] == "2"]
    match = lambda own, names: any(own and (own[:12] in n or n[:12] in own) for n in names)  # noqa: E731
    cands = []
    for b in bbls:
        p = retry(PL.pluto, b)
        if p:
            lf = lot_fields_one(b, p)
            own = clean(p.get("ownername"))
            # 2 = owned by the seller, 1 = unknown owner, 0 = owned by the buyer (the receiving lot, never the granting one)
            score = 2 if match(own, p1) else (0 if match(own, p2) else 1)
            cands.append((score, lf["unused_bsf"] or 0, lf))
    if not cands:
        return {}
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    lf = cands[0][2]
    lf["granting_lot_match"] = {2: "owner name", 1: "most unused BSF (not the buyer's lot)", 0: "most unused BSF"}[cands[0][0]]
    return lf


def term_years(note, year):
    m = re.search(r"(?:to|through|until)\s+(20\d{2}|21\d{2}|22\d{2})", note)
    if m:
        return int(m.group(1)) - year, "expiration in review note"
    m = re.search(r"(\d{2,3})-yr", note)
    if m:
        return int(m.group(1)), "term in review note"
    return 99, "assumed 99 (term not found)"


def implied_r0(pv, year, n, g):
    d = 1.10 * AFR_LT.get(year, 4.0) / 100
    return pv / n if abs(d - g) < 1e-9 else pv * (d - g) / (1 - ((1 + g) / (1 + d)) ** n)


def gl_decision(cls, note, price, parties, unit):
    if note.startswith("EXCLUDE:"):
        return "exclude", note[9:].strip(), ""
    if "assignment" in note.lower():
        return "exclude", "assignment of an existing leasehold (leasehold/building sale price, not ground value)", ""
    if re.search(NONMARKET, parties) or re.search(r"PACT|HDFC", note):
        return "exclude", "non-market: NYCHA PACT/RAD, HDFC, telecom tower or nonprofit lease", ""
    if "(sublease)" in note:
        return "exclude", "sublease (a leasehold sandwich position, not the ground owner's lease)", ""
    if re.search(AFFILIATED, note):
        return "exclude", "non-market or related-party lease (affordable housing, campus, pier or affiliated parties)", ""
    if re.search(r"building value|improved property", note, re.I):
        return "exclude", "lease of an existing building; the consideration is building value, not ground value", ""
    if unit or cls == "GLL":
        return "exclude", "lease of a condo unit / office unit (space lease), not land", ""
    if not price:
        return "exclude", "no consideration and no rent stated; keep only as location evidence", ""
    if "portion of lot" in note:
        return "include_modified", "lease covers part of the lot", "BSF of the whole lot overstates the leased land; verify the land area"
    if re.search(r"amend|extension|extended|modification|restated", note, re.I):
        return "include_modified", "amended / extended lease with consideration", "adjust for remaining term"
    return "include", "new long-term ground lease of the whole lot between private parties", ""


def engine_fee(rec):
    sub = subject_from_comp({"bbl": rec["primary_bbl"], "lat": rec["lat"], "lon": rec["lon"], "nta_code": rec["nta_code"],
                             "zonedist1": rec["zonedist1"], "max_far": rec["max_far"], "lot_bsf": rec["bsf"], "mih": "N",
                             "subway_dist_m": rec.get("subway_dist_m")})
    f = devsite.fee_ppbsf(sub, rec["deal_date"], exclude_bbl=rec["primary_bbl"])
    return f["fee_ppbsf"] or None


def base_rec(d, structure, note, parties_all):
    m = M[d]
    names = P.get(d, [])
    dd = (m.get("document_date") or m.get("recorded_datetime") or "")[:10]
    pre = "GL" if structure == "ground_lease" else "AR"
    return {"comp_id": f"{pre}-{d}", "sale_id": f"{pre}-{d}", "structure": structure, "is_synthetic": False, "source": "acris_ocr",
            "verified": True, "review": "manual", "source_doc_id": d, "crfn": m.get("crfn"), "doc_type": m.get("doc_type"),
            "grantor_lessor": "; ".join(p["name"] for p in names if p.get("party_type") == "1")[:120],
            "grantee_lessee": "; ".join(p["name"] for p in names if p.get("party_type") == "2")[:120],
            "deal_date": dd, "deal_year": int(dd[:4]), "borough_name": "Brooklyn", "notes": note}


new_in, new_ex = [], []
# ---------------------------------------------------------------- ground leases
for d, (cls, rent, note) in J["gl"].items():
    if cls == "NO":
        continue
    bbls = bbl_list(d)
    if not bbls or not bbls[0].startswith("3"):
        continue
    unit = any(1001 <= int(b[-4:]) <= 6999 for b in bbls)
    parties = " ".join(p["name"] for p in P.get(d, [])).upper()
    amt = float(M[d].get("document_amt") or 0)
    price = amt if amt >= 10000 else None
    rec = base_rec(d, "ground_lease", note, parties)
    dec, reason, mod = gl_decision(cls, note, price, parties, unit)
    rec.update({"tier": cls, "gl_class": cls, "decision": dec, "reason": reason, "modification": mod, "all_bbls": ";".join(bbls),
                "lots_in_deal": len(bbls), "price": price, "stated_annual_rent": rent,
                "lease_event": "amendment/extension" if mod == "adjust for remaining term" else "new/memorandum",
                "leased_premises": "condo unit(s)" if unit else "entire lot"})
    if dec == "exclude":
        new_ex.append(rec)
        continue
    rec.update(gl_lot_fields(bbls))
    year = rec["deal_year"]
    n, src = term_years(note, year)
    rec.update({"pv_term_years": n, "pv_term_source": src, "pv_discount_rate_assumed": round(1.10 * AFR_LT.get(year, 4.0) / 100, 4)})
    rec["implied_yr1_rent_flat"] = round(implied_r0(price, year, n, 0.0))
    rec["implied_yr1_rent_2pct_bumps"] = round(implied_r0(price, year, n, 0.02))
    rec["fit_weight"] = 1.0 if dec == "include" else 0.5
    rec["comp_metric_value"] = rec["implied_yr1_rent_flat"]
    rec["comp_metric_sf"] = rec.get("bsf")
    v, s = rec["comp_metric_value"], rec["comp_metric_sf"]
    rec["comp_metric_per_bsf"] = rec["price_per_sf"] = rec["price_per_bsf"] = round(v / s, 4) if v and s else None
    rec["sf"] = s
    rec["consideration_per_bsf"] = round(price / s, 2) if s else None
    rec["comp_usable"] = bool(rec["comp_metric_per_bsf"])
    if rec.get("condo_unit_mapping") == "condo_unit_to_billing_lot" and rec["decision"] == "include":
        rec.update({"decision": "include_modified", "fit_weight": 0.5, "modification": "BSF from the condo billing lot; verify the land area covered"})
    if not rec.get("nta_code") or not rec["comp_usable"]:
        rec.update({"decision": "exclude", "reason": "lot not resolvable in PLUTO / NTA (no BSF)"})
        new_ex.append(rec)
        continue
    fee = engine_fee(rec)
    rec["engine_fee_ppbsf_at_deal"] = round(fee, 2) if fee else None
    share = rec["comp_metric_per_bsf"] / fee if fee else None
    rec["yr1_rent_pct_of_engine_land"] = round(share, 4) if share else None
    if share is not None and share < 0.005:
        rec.update({"decision": "exclude", "reason": "consideration too small for the whole lot (implied yr-1 rent under 0.5% of land value): partial lot, amendment fee or partial payment"})
        new_ex.append(rec)
        continue
    new_in.append(rec)

# ---------------------------------------------------------------- air rights
for d, (cls, sf_stated, retained, note) in J["ar"].items():
    bbls = bbl_list(d)
    if not bbls or not bbls[0].startswith("3"):
        continue
    parties = " ".join(p["name"] for p in P.get(d, [])).upper()
    amt = float(M[d].get("document_amt") or 0)
    price = amt if amt >= 10000 else None
    rec = base_rec(d, "air_rights", note, parties)
    rec.update({"all_bbls": ";".join(bbls), "lots_in_deal": len(bbls), "price": price, "rights_sf_stated": sf_stated,
                "transfer_mechanism": "zoning lot merger (ZR 12-10)"})
    lf = ar_lot_fields(d, bbls)
    rec.update(lf)
    if sf_stated:
        rec.update({"tier": "A", "rights_sf": sf_stated, "rights_sf_source": "stated"})
    elif retained is not None and lf.get("bsf"):
        rec.update({"tier": "B", "rights_sf": round(max(0.0, lf["bsf"] - retained), 2), "all_rights_language": True,
                    "rights_sf_source": "derived: lot BSF less the SF the owner keeps (stated)"})
    else:
        rec.update({"tier": "C", "rights_sf": None, "rights_sf_source": None})
    grantor = rec["grantor_lessor"].upper()
    if note.startswith("EXCLUDE:"):
        dec, reason, mod = "exclude", note[9:].strip(), ""
    elif not price:
        dec, reason, mod = "exclude", "no price (nominal or $0); keep only as location evidence", ""
    elif rec["tier"] == "C" or not rec.get("rights_sf"):
        dec, reason, mod = "exclude", "price but no SF transferred stated; not a $/SF comp", ""
    elif rec["rights_sf"] < 500:
        dec, reason, mod = "exclude", "tiny transfer (<500 SF)", ""
    elif rec["tier"] == "B":
        dec, reason, mod = "include_modified", "price stated, SF not stated (all excess rights)", "SF derived from the lot's BSF less the SF the owner keeps; weight down"
    elif re.search(NONPROFIT_SELLER, grantor):
        dec, reason, mod = "include_modified", "public / nonprofit / utility seller (pricing may be non-market)", "weight down"
    elif "community facility" in note:
        dec, reason, mod = "include_modified", "community facility floor area only", "weight down"
    elif "VERIFY" in note:
        dec, reason, mod = "include_modified", "SF conveyed needs a second look", "verify SF in the PDF"
    else:
        dec, reason, mod = "include", "arm's-length transfer with stated price and SF", ""
    rec.update({"decision": dec, "reason": reason, "modification": mod})
    if dec == "exclude" or not lf:
        if dec != "exclude":
            rec.update({"decision": "exclude", "reason": "lot not resolvable in PLUTO / NTA"})
        new_ex.append(rec)
        continue
    rec["fit_weight"] = 1.0 if dec == "include" else 0.5
    rec["comp_metric_value"] = price
    rec["comp_metric_sf"] = rec["sf"] = rec["rights_sf"]
    rec["comp_metric_per_bsf"] = rec["price_per_sf"] = rec["price_per_bsf"] = round(price / rec["rights_sf"], 2)
    rec["comp_usable"] = True
    rec["granting_lot_unused_bsf_est"] = lf.get("unused_bsf")
    fee = engine_fee(rec)
    rec["engine_fee_ppbsf_at_deal"] = round(fee, 2) if fee else None
    ratio = rec["price_per_sf"] / fee if fee else None
    rec["ratio_to_engine_fee"] = round(ratio, 4) if ratio else None
    if ratio is not None and (ratio < 0.10 or ratio > 3.0):
        rec.update({"decision": "exclude", "reason": f"implausible $/SF against the lot's fee land value ({ratio:.2f}x): price looks partial or the SF is wrong"})
        new_ex.append(rec)
        continue
    if not rec.get("nta_code"):
        rec.update({"decision": "exclude", "reason": "lot not resolvable in PLUTO / NTA"})
        new_ex.append(rec)
        continue
    new_in.append(rec)

# ---------------------------------------------------------------- Traded-sourced deals (v4.1, 2026-12-03)
# Deals the ACRIS pull missed or misjudged, checked against the ACRIS API and approved by the user as good comps. No PDF
# was read: price, date and SF come from the Traded article (or the ACRIS amount where noted). See traded_deals.json.
TRADED = json.load(open(HERE / "brooklyn" / "traded_deals.json"))
replaced = {t["source_doc_id"] for t in TRADED if t.get("source_doc_id")}
new_ex = [r for r in new_ex if r.get("source_doc_id") not in replaced]
for t in TRADED:
    rec = {"comp_id": t["comp_id"], "sale_id": t["comp_id"], "structure": t["structure"], "is_synthetic": False,
           "source": "traded+acris_api", "verified": True, "review": "manual (Traded article + ACRIS API, no PDF)",
           "source_doc_id": t.get("source_doc_id"), "crfn": None, "doc_type": t.get("doc_type"),
           "grantor_lessor": t.get("grantor", ""), "grantee_lessee": t.get("grantee", ""), "deal_date": t["deal_date"],
           "deal_year": int(t["deal_date"][:4]), "borough_name": "Brooklyn", "notes": t["notes"], "traded_url": t["url"],
           "all_bbls": ";".join(t["bbls"]), "lots_in_deal": len(t["bbls"]), "price": t["price"], "tier": "T",
           "decision": "include", "reason": t["reason"], "modification": "", "fit_weight": 1.0}
    if t["structure"] == "ground_lease":
        rec.update(gl_lot_fields(t["bbls"]))
        year, n = rec["deal_year"], t.get("term_years", 99)
        rec.update({"gl_class": "GL", "lease_event": "new/memorandum", "leased_premises": "entire lot", "stated_annual_rent": None,
                    "pv_term_years": n, "pv_term_source": "Traded article", "pv_discount_rate_assumed": round(1.10 * AFR_LT.get(year, 4.0) / 100, 4),
                    "implied_yr1_rent_flat": round(implied_r0(t["price"], year, n, 0.0)),
                    "implied_yr1_rent_2pct_bumps": round(implied_r0(t["price"], year, n, 0.02))})
        if t.get("price_basis") == "total_lease_value":   # Traded's figure is the rent summed over the term, not a PV
            rec.update({"pv_term_source": "Traded article (price read as total lease value)", "pv_discount_rate_assumed": None,
                        "implied_yr1_rent_flat": round(t["price"] / n),
                        "implied_yr1_rent_2pct_bumps": round(t["price"] * 0.02 / (1.02 ** n - 1))})
        rec["comp_metric_value"] = rec["implied_yr1_rent_flat"]
        rec["comp_metric_sf"] = rec["sf"] = rec.get("bsf")
        rec["consideration_per_bsf"] = round(t["price"] / rec["bsf"], 2)
    else:
        lf = {}
        for b in t["granting_bbls"]:   # the granting lots together (neighbors that sold their rights)
            p = retry(PL.pluto, b)
            if p:
                one = lot_fields_one(b, p)
                if not lf or (one["unused_bsf"] or 0) > (lf["unused_bsf"] or 0):
                    lf = one
        rec.update(lf)
        rec.update({"granting_lot_match": "Traded article", "rights_sf": t["rights_sf"], "rights_sf_stated": t["rights_sf"],
                    "rights_sf_source": "Traded article", "transfer_mechanism": "zoning lot merger (ZR 12-10)"})
        rec["comp_metric_value"] = t["price"]
        rec["comp_metric_sf"] = rec["sf"] = t["rights_sf"]
    v, s = rec["comp_metric_value"], rec["comp_metric_sf"]
    rec["comp_metric_per_bsf"] = rec["price_per_sf"] = rec["price_per_bsf"] = round(v / s, 4)
    rec["comp_usable"] = True
    fee = engine_fee(rec)
    rec["engine_fee_ppbsf_at_deal"] = round(fee, 2) if fee else None
    if fee and t["structure"] == "ground_lease":
        rec["yr1_rent_pct_of_engine_land"] = round(rec["comp_metric_per_bsf"] / fee, 4)
    elif fee:
        rec["ratio_to_engine_fee"] = round(rec["comp_metric_per_bsf"] / fee, 4)
    new_in.append(rec)

# ---------------------------------------------------------------- assemble v4 (Manhattan v3 + Brooklyn)
comps = V3["comps"] + new_in
ex_keys = list(V3["excluded_real"][0].keys())
excluded = V3["excluded_real"] + [{k: r.get(k) for k in ex_keys} | {"borough_name": "Brooklyn"} for r in new_ex]
rows = list(V3["structure_comps_rows"])
for c in new_in:
    gl = c["structure"] == "ground_lease"
    rows.append({"structure": c["structure"], "source": "acris_review", "source_ref": c["comp_id"], "bbl": c["primary_bbl"],
                 "address": c["address"], "nta_code": c["nta_code"], "deal_date": c["deal_date"], "price": c["comp_metric_value"],
                 "sf": c["comp_metric_sf"], "price_per_sf": c["comp_metric_per_bsf"], "implied_multiple": None, "verified": True,
                 "verified_by": "ocr-review", "lat": c["lat"], "lon": c["lon"],
                 "notes": ("GL price = implied yr-1 rent, sf = lot BSF. " if gl else "") + (c["notes"] or "")})
meta = dict(V3["meta"])
meta.update({"title": "Lotwise structure comps: Manhattan and Brooklyn ground leases and air rights (real OCR-verified deals only, v4)",
             "built": date.today().isoformat(), "real_rows": len(comps), "synthetic_rows": 0,
             "boroughs": {"Manhattan": sum(1 for c in comps if c.get("borough_name", "Manhattan") == "Manhattan"),
                          "Brooklyn": sum(1 for c in comps if c.get("borough_name") == "Brooklyn")},
             "v4_note": "Brooklyn added from the ACRIS Files Batch 2 download (Brooklyn PDFs.xlsx, documents dated 2022 on), judged doc by doc (brooklyn/judgments_bk.json)."})
out = {"meta": meta, "data_dictionary": V3["data_dictionary"], "comps": comps, "excluded_real": excluded,
       "structure_comps_rows": rows, "nta_summary": V3["nta_summary"], "nta_adjacency": V3["nta_adjacency"],
       "benchmarks": V3["benchmarks"]}
(HERE / "lotwise_structure_comps_mn_bk.json").write_text(json.dumps(out, indent=1, default=str))
bk_cols = ["comp_id", "structure", "decision", "reason", "modification", "tier", "fit_weight", "deal_date", "address", "primary_bbl",
           "all_bbls", "nta_code", "nta_name", "grantor_lessor", "grantee_lessee", "price", "rights_sf", "rights_sf_source",
           "price_per_sf", "pv_term_years", "implied_yr1_rent_flat", "bsf", "comp_metric_per_bsf", "engine_fee_ppbsf_at_deal",
           "ratio_to_engine_fee", "yr1_rent_pct_of_engine_land", "granting_lot_match", "notes"]
with pd.ExcelWriter(HERE / "Lotwise_Structure_Comps_Manhattan_Brooklyn.xlsx") as xw:
    pd.DataFrame([{"field": k, "value": json.dumps(v) if isinstance(v, dict) else v} for k, v in meta.items()]).to_excel(xw, sheet_name="README_Key", index=False)
    pd.DataFrame(comps).to_excel(xw, sheet_name="Structure_Comps", index=False)
    pd.DataFrame([c for c in comps if c["structure"] == "air_rights"]).to_excel(xw, sheet_name="Air_Rights", index=False)
    pd.DataFrame([c for c in comps if c["structure"] == "ground_lease"]).to_excel(xw, sheet_name="Ground_Leases", index=False)
    pd.DataFrame(new_in + new_ex).reindex(columns=bk_cols).to_excel(xw, sheet_name="Brooklyn_Audit", index=False)
    pd.DataFrame(rows).to_excel(xw, sheet_name="DB_structure_comps", index=False)
    pd.DataFrame(excluded).to_excel(xw, sheet_name="Excluded_Real", index=False)
print("kept", Counter((c.get("borough_name", "Manhattan"), c["structure"]) for c in comps))
print("Brooklyn kept", len(new_in), Counter(c["decision"] for c in new_in), "| excluded", len(new_ex))
for r in new_ex:
    print("  EX", r["comp_id"], (r.get("address") or "")[:28], "|", r["reason"][:110])
for r in new_in:
    print("  IN", r["comp_id"], (r.get("address") or "")[:28], r["decision"], "per", r["comp_metric_per_bsf"], "fee", r.get("engine_fee_ppbsf_at_deal"),
          "ratio", r.get("ratio_to_engine_fee") or r.get("yr1_rent_pct_of_engine_land"), r.get("granting_lot_match") or "")
