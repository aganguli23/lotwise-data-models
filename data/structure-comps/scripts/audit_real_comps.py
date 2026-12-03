"""Audit every REAL ground lease / air rights row: include / include_modified / exclude, with reasons drawn from the
OCR'd documents and ACRIS parties.  Writes Lotwise_Structure_Comps_Audit.xlsx + audit json (does not touch the master).
usage: python audit_real_comps.py <scratch_dir> <out_dir>"""
import json, math, re, sys

import numpy as np
import pandas as pd

S, OUT = sys.argv[1:3]
api = json.load(open(f"{S}/work/api.json"))
import os
# pass 1 of a rebuild: audit every real row straight from the pre-audit build (work/structure_all.pkl)
c = (pd.read_pickle(f"{S}/work/structure_all.pkl") if os.environ.get("AUDIT_FROM_PICKLE") == "1"
     else pd.DataFrame(json.load(open(f"{OUT}/lotwise_structure_comps_manhattan.json"))["comps"]))
R = c[~c.is_synthetic].copy()


def parties(doc):
    ps = api["parties"].get(doc, [])
    return ("; ".join(p["name"] for p in ps if p["party_type"] == "1")[:120],
            "; ".join(p["name"] for p in ps if p["party_type"] == "2")[:120])


R[["grantor_lessor", "grantee_lessee"]] = [parties(d) for d in R.source_doc_id]
allp = (R.grantor_lessor + " " + R.grantee_lessee).str.upper()

# ---------------------------------------------------------------- air rights
AR_RELATED = {"2025102700857010": "144 Fulton Owner -> 140 Fulton Owner looks like one sponsor; $55/SF far below area",
              "2026033100765006": "14 Convent borrower entity -> 16 Convent; derived SF unreliable"}
AR_PROGRAM = {"2017092900227001", "2019011001202001", "2025122800029005", "2018120500198005", "2021081001241004", "2016021701313001"}
AR_PUBLIC_SELLER = r"HOUSING AUTHORITY|UHAB|ACADEMY OF MEDICI|GARDEN TRUST|CHRISTIAN CENTER|HDFC|TRANSIT AUTHORIT|MTA REALTY"


def ar_decision(r):
    if r.tier in ("D", "E"):
        return "exclude", "no price (nominal or $0); keep only as location evidence", ""
    if r.tier == "C":
        if "light" in (r.notes or "").lower():
            return "exclude", "light and air easement, not a floor area transfer", ""
        return "exclude", "price but no SF transferred stated; not a $/SF comp", ""
    if r.comp_quality_flag == "price looks partial":
        return "exclude", "price looks partial / deposit (implausible $/SF)", ""
    if r.source_doc_id in AR_RELATED:
        return "exclude", "possible related-party: " + AR_RELATED[r.source_doc_id], ""
    if r.rights_sf and r.rights_sf < 500:
        return "exclude", "tiny transfer to a condo board (<500 SF)", ""
    if r.tier == "B":
        if (r.price_per_sf or 0) < 50:
            return "exclude", "all-rights deal but PLUTO-derived SF gives implausible $/SF (derived SF wrong)", ""
        return "include_modified", "price stated, SF not stated (all excess rights)", "SF derived from PLUTO unused BSF of the lot with most unused BSF; weight down"
    if r.source_doc_id in AR_PROGRAM:
        return "include_modified", "district program pricing (" + (r.transfer_mechanism or "") + ")", "keep in a separate program bucket; do not let it set the NTA multiple alone"
    if re.search(AR_PUBLIC_SELLER, (r.grantor_lessor or "").upper()):
        return "include_modified", "public / nonprofit / HDFC seller (pricing may be non-market)", "weight down"
    if (r.notes or "").find("VERIFY") >= 0:
        return "include_modified", "SF conveyed needs a second look", "verify SF in the PDF"
    return "include", "arm's-length transfer with stated price and SF", ""


# ---------------------------------------------------------------- ground lease
NONMARKET = r"HOUSING AUTHORITY|PACT|CROWN CASTLE|TOWERS|CHILDREN'S ZONE|HOUSING DEVELOPMENT FUND"
UNIT_LAND_GL_OK = {"2024040400762001": "A&R ground lease of land under 885 Third recorded against the unit",
                   "2025091801122001": "General Theological Seminary campus overlease to 2124"}
GL_EXCLUDE = {"2023081800293001": "99-yr lease of the Gramercy Park Hotel building (improved property); consideration is hotel value",
              "2023100500805001": "lease of an existing building with dev-rights reversion; $2,061/BSF is building value",
              "2026073000718002": "99-yr lease of land + existing building at 434 6th Ave; $1,750/BSF is building value",
              "2024013100341001": "A&R of an existing ground lease; $5M is not the ground value of 745 7th Ave",
              "2021112400091005": "companion of the 424 E 90th lease (same parties, smaller amount)",
              "2025030500646001": "memorandum of lease + ROFR in the 136 E 57th chain; terms not stated, likely not a new ground lease",
              "2021042601609001": "BPCA first amendment (Site 14B), not a new lease"}
GL_MODIFIED = {"2025050500364001": ("term extension to 2121 priced", "consideration = PV of rent over the extended term; adjust for remaining term"),
               "2024021500394001": ("term extension to 2147 priced", "consideration = PV of rent over the extended term; adjust for remaining term"),
               "2025102300155001": ("75-yr net lease of an existing office building with ROFO", "improved-property lease; land share must be backed out"),
               "2021053100042001": ("lease of an existing townhouse (land + building) with rent schedule and $10M purchase option", "improved property: yr-1 rent ~$433k (backed out of yr 26 = $905,768 at 3%/yr) is 4.3% of the $10M option price; useful as a rent/value check, not a land comp"),
               "2023080300495007": ("MTA-owned land (public landlord)", "public landlord bucket"),
               }
BPCA = r"BATTERY PARK CITY"


def gl_decision(r):
    d = r.source_doc_id
    if r.lease_event == "assignment" or "assignment of ground leasehold" in (r.notes or ""):
        return "exclude", "assignment of an existing leasehold (leasehold/building sale price, not ground value)", ""
    if r.lease_event == "termination":
        return "exclude", "termination", ""
    if re.search(NONMARKET, allp[r.name]):
        return "exclude", "non-market: NYCHA PACT/RAD, HDFC, telecom tower or nonprofit lease", ""
    if d in GL_EXCLUDE:
        return "exclude", GL_EXCLUDE[d], ""
    # 2026-11-23 rebuild: rules for the new review notes (sublease chains, affordable-housing and related-party deals)
    n = r.notes or ""
    if "(sublease)" in n:
        return "exclude", "sublease (a leasehold sandwich position, not the ground owner's lease)", ""
    if re.search(r"PACT|HDFC|HDC affiliate|affiliated|Friends Seminary|Port Authority|Pier 57|Cornell Tech|companion", n):
        return "exclude", "non-market or related-party lease (affordable housing, campus, pier or affiliated parties)", ""
    if re.search(r"building value|improved property", n, re.I):
        return "exclude", "lease of an existing building; the consideration is building value, not ground value", ""
    if r.leased_premises == "condo unit(s)" and d not in UNIT_LAND_GL_OK:
        return "exclude", "lease of a condo unit / office unit (space lease), not land", ""
    if not (pd.notna(r.price) and r.price >= 10000) and not pd.notna(r.stated_annual_rent) and r.source_doc_id != "2021053100042001":
        return "exclude", "no consideration and no rent stated; keep only as location evidence", ""
    if d in GL_MODIFIED:
        return "include_modified", *GL_MODIFIED[d]
    if d in UNIT_LAND_GL_OK:
        return "include_modified", UNIT_LAND_GL_OK[d], "BSF from the condo billing lot; verify the land area covered"
    if "(public landlord)" in (r.notes or ""):
        return "include_modified", "public landlord lease", "public landlord bucket"
    if re.search(BPCA, allp[r.name]) or "BPCA" in (r.notes or ""):
        return "include_modified", "Battery Park City Authority A&R ground lease (public landlord, PILOT structure)", "public landlord bucket; BSF uses built floor area (BPC has no table FAR)"
    if r.lease_event == "amendment/extension":
        return "include_modified", "amended / extended lease with consideration", "adjust for remaining term"
    return "include", "new long-term ground lease of the whole lot between private parties", ""


R[["decision", "reason", "modification"]] = [ar_decision(r) if r.structure == "air_rights" else gl_decision(r) for _, r in R.iterrows()]

# ---------------------------------------------------------------- GL: consideration (PV of rent) -> implied starting rent
AFR_LT = {2016: 2.3, 2017: 2.7, 2018: 3.0, 2019: 2.8, 2020: 1.4, 2021: 2.0, 2022: 3.0, 2023: 4.2, 2024: 4.6, 2025: 4.8, 2026: 4.7}


def implied_r0(pv, year, years, g):
    d = 1.10 * AFR_LT.get(int(year), 4.0) / 100
    n = int(years) if years and years == years and years > 0 else 99
    if abs(d - g) < 1e-6:
        return pv / n
    return pv * (d - g) / (1 - ((1 + g) / (1 + d)) ** n)


gl = R.structure.eq("ground_lease") & R.price.notna()


def term_for(r):
    if r.source_doc_id == "2025102300155001":
        return 75, "term read from PDF (75 yrs)"
    m = re.search(r"(?:to|through|until)\s+(20\d{2}|21\d{2})", r.notes or "")
    if m and r.deal_year == r.deal_year:
        return int(m.group(1)) - int(r.deal_year), "expiration in review note"
    m = re.search(r"(\d{2,3})-yr", r.notes or "")
    if m:
        return int(m.group(1)), "term in review note"
    if r.years_remaining_at_deal == r.years_remaining_at_deal and r.years_remaining_at_deal >= 30:
        return int(r.years_remaining_at_deal), "expiration parsed from OCR"
    return 99, "assumed 99 (term not found)"


R[["pv_term_years", "pv_term_source"]] = [term_for(r) if g_ else (None, None) for (_, r), g_ in zip(R.iterrows(), gl)]
R["pv_discount_rate_assumed"] = np.where(gl, R.deal_year.map(lambda y: round(1.10 * AFR_LT.get(int(y), 4.0) / 100, 4) if y == y else None), None)
R["implied_yr1_rent_flat"] = [round(implied_r0(p, y, n, 0.0)) if g_ else None for p, y, n, g_ in zip(R.price, R.deal_year, R.pv_term_years, gl)]
R["implied_yr1_rent_2pct_bumps"] = [round(implied_r0(p, y, n, 0.02)) if g_ else None for p, y, n, g_ in zip(R.price, R.deal_year, R.pv_term_years, gl)]
R.loc[R.source_doc_id.eq("2021053100042001"), "implied_yr1_rent_flat"] = 432600
R["yr1_rent_pct_of_fee_surface_land"] = (R.implied_yr1_rent_flat.astype(float) / R.est_land_value_fee_surface).round(4)
R["land_value_at_4pct_rule"] = (R.implied_yr1_rent_flat.astype(float) / 0.04).round(-3)
R["land_per_bsf_at_4pct_rule"] = (R.land_value_at_4pct_rule / R.bsf).round(2)
# consideration far too small for the whole lot (partial lot, amendment fee or a partial payment): implied yr-1 rent under
# 0.5% of the lot's land value on the fee surface (the prior is 4%)
tiny = R.structure.eq("ground_lease") & R.decision.ne("exclude") & (R.yr1_rent_pct_of_fee_surface_land.astype(float) < 0.005)
R.loc[tiny, ["decision", "reason", "modification"]] = ["exclude", "consideration too small for the whole lot (implied yr-1 rent under 0.5% of land value): partial lot, amendment fee or partial payment", ""]

cols = ["comp_id", "structure", "decision", "reason", "modification", "tier", "doc_type", "lease_event", "leased_premises",
        "deal_date", "nta_name", "address", "primary_bbl", "grantor_lessor", "grantee_lessee", "price", "sf", "price_per_sf",
        "rights_sf_source", "transfer_mechanism", "years_remaining_at_deal", "stated_annual_rent", "fee_surface_ppbsf_at_deal",
        "prelim_ratio_to_fee_surface", "pv_discount_rate_assumed", "pv_term_years", "pv_term_source", "implied_yr1_rent_flat", "implied_yr1_rent_2pct_bumps",
        "yr1_rent_pct_of_fee_surface_land", "land_per_bsf_at_4pct_rule", "far_source", "notes"]
A = R[cols].sort_values(["structure", "decision", "price"], ascending=[True, True, False])

summ = A.groupby(["structure", "decision"]).size().unstack(fill_value=0)
ar_inc = A[(A.structure == "air_rights") & A.decision.isin(["include", "include_modified"])]
gl_inc = A[(A.structure == "ground_lease") & A.decision.isin(["include", "include_modified"])]
stats = {
    "counts": {s: summ.loc[s].to_dict() for s in summ.index},
    "air_rights_included_ratio_to_fee_surface": {"median": round(float(ar_inc.prelim_ratio_to_fee_surface.median()), 3),
                                                  "p25": round(float(ar_inc.prelim_ratio_to_fee_surface.quantile(.25)), 3),
                                                  "p75": round(float(ar_inc.prelim_ratio_to_fee_surface.quantile(.75)), 3),
                                                  "median_price_per_sf": round(float(ar_inc.price_per_sf.median()), 2)},
    "ground_lease_included_yr1_rent_pct_of_fee_surface_land": {"median": round(float(gl_inc.yr1_rent_pct_of_fee_surface_land.median()), 4),
                                                               "p25": round(float(gl_inc.yr1_rent_pct_of_fee_surface_land.quantile(.25)), 4),
                                                               "p75": round(float(gl_inc.yr1_rent_pct_of_fee_surface_land.quantile(.75)), 4)},
    "exclusion_reasons": {f"{a} | {b}": int(v) for (a, b), v in A[A.decision == "exclude"].groupby(["structure", "reason"]).size().sort_values(ascending=False).head(20).items()},
}
with pd.ExcelWriter(f"{OUT}/Lotwise_Structure_Comps_Audit.xlsx") as xw:
    pd.DataFrame([{"structure": s, **v} for s, v in stats["counts"].items()]).to_excel(xw, sheet_name="Summary", index=False)
    A.to_excel(xw, sheet_name="Audit_All_Real", index=False)
    A[A.decision != "exclude"].to_excel(xw, sheet_name="Keep_or_Modify", index=False)
    A[A.decision == "exclude"].to_excel(xw, sheet_name="Excluded", index=False)
json.dump({"stats": stats, "rows": json.loads(A.to_json(orient="records"))}, open(f"{OUT}/structure_comps_audit.json", "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
pd.set_option("display.width", 250)
print(gl_inc[gl_inc.price.notna() | gl_inc.stated_annual_rent.notna()][["address", "decision", "price", "price_per_sf", "pv_term_years", "implied_yr1_rent_flat", "implied_yr1_rent_2pct_bumps", "yr1_rent_pct_of_fee_surface_land", "land_per_bsf_at_4pct_rule", "fee_surface_ppbsf_at_deal"]].to_string(index=False))
