"""Write the Lotwise structure-comps master xlsx + json from build_structure_comps.py outputs.
usage: python write_outputs.py <scratch_dir> <out_dir>"""
import json, sys
from datetime import date

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

S, OUT = sys.argv[1:3]
A = pd.read_pickle(f"{S}/work/structure_all.pkl")
EX = pd.read_pickle(f"{S}/work/structure_excluded.pkl")
NTA = pd.read_pickle(f"{S}/work/structure_nta.pkl")
ADJ = json.load(open(f"{S}/work/nta_adj.json"))
QA = json.load(open(f"{S}/work/structure_qa.json"))

A.loc[A.is_synthetic, "owner_name"] = None          # real lots, fictional deals: never attach a real owner to a fake deal
A["engine_base_ppbsf"] = np.nan                       # filled by the Lotwise comps engine (5 fee comps, 2-yr window)
A["implied_multiple"] = np.nan                        # = comp_metric_per_bsf / engine_base_ppbsf, filled by calibration
A.loc[A.is_synthetic, ["grantor_lessor", "grantee_lessee"]] = None
A["zr_sections"] = A.zr_sections.fillna("")

COLS = [
    # identity
    ("comp_id", "Comp key (AR-/GL- + ACRIS document_id for real; SYN-AR-/SYN-GL- for synthetic)"),
    ("sale_id", "Alias of comp_id so Lotwise comp code can treat these like dev_site_sales rows"),
    ("structure", "air_rights or ground_lease (Lotwise structure value)"),
    ("is_synthetic", "TRUE = generated mock comp (fictional deal on a real Manhattan lot)"),
    ("synthetic_parent_id", "Real comp the synthetic row was modeled on"),
    ("source", "acris_ocr (real, OCR of user-downloaded ACRIS PDFs, hand reviewed) or synthetic_v1"),
    ("verified", "TRUE for real comps whose price/SF was confirmed by hand from the OCR text"),
    ("tier", "Air rights: A price+SF, B price+all rights (SF derived), C price only, D SF/all rights no price, E vague. Ground lease: GL explicit ground lease, GLL ground-lease-like"),
    ("review", "manual / auto / synthetic"),
    ("decision", "Audit decision for real rows: include / include_modified (synthetic rows: synthetic)"),
    ("reason", "Why the real row was kept (see Excluded_Real for dropped rows)"),
    ("modification", "What to adjust or how to weight an include_modified row"),
    ("fit_weight", "Weight in the NTA fit: include 1.0, include_modified 0.5, program pricing / public landlord 0.25, rent check only 0"),
    ("grantor_lessor", "ACRIS party 1 (real rows only)"),
    ("grantee_lessee", "ACRIS party 2 (real rows only)"),
    ("source_doc_id", "ACRIS document_id (real only)"),
    ("crfn", "ACRIS CRFN (real only)"),
    ("doc_type", "ACRIS doc type (DEVR, MLEA, LEAS, ASSTO, TERL)"),
    # date / location
    ("deal_date", "Document date (real) or simulated deal date (synthetic)"),
    ("deal_year", "Year of deal_date"),
    ("borough_name", "Borough (all Manhattan)"),
    ("nta_code", "NTA 2020 code (point-in-polygon on the primary lot)"),
    ("nta_name", "NTA 2020 name"),
    ("primary_bbl", "Largest lot on the document (Lotwise convention); condo unit lots map to the block's billing lot"),
    ("all_bbls", "All BBLs on the document (semicolon list)"),
    ("lots_in_deal", "Number of lots on the document"),
    ("address", "PLUTO address of primary_bbl"),
    ("lat", "Latitude (PLUTO)"),
    ("lon", "Longitude (PLUTO)"),
    ("subway_dist_m", "Meters to nearest MTA subway station (same method as Lotwise batch1)"),
    # Lotwise lot fields
    ("zonedist1", "Primary zoning district (PLUTO, today)"),
    ("zoning_family", "Residential / Commercial / Manufacturing / Mixed use (M/R)"),
    ("split_zone", "Y if a second zoning district"),
    ("special_district", "Y if in a special purpose district"),
    ("spdist1", "Special purpose district code"),
    ("commercial_overlay", "Y if C1/C2 overlay"),
    ("mih", "Y if PLUTO MIH option 1-3 applies"),
    ("land_sf", "Lot area SF (PLUTO)"),
    ("max_far", "Max as-of-right FAR, narrow street, no bonuses (Lotwise FAR lookup; PLUTO fallback flagged in far_source)"),
    ("max_far_wide", "Max FAR on a wide street"),
    ("far_source", "lotwise_far_lookup / pluto_fallback / builtfar_proxy (no FAR available, e.g. Battery Park City; BSF = existing floor area) / unresolved"),
    ("bsf", "Buildable SF of the lot = land_sf x max_far (Lotwise definition)"),
    ("bsf_wide", "BSF using wide-street FAR"),
    ("bsf_qah", "BSF using QAH FAR where the table has one"),
    ("bldgarea", "Existing building area SF (PLUTO)"),
    ("builtfar", "Built FAR (PLUTO)"),
    ("unused_bsf", "bsf - bldgarea, floored at 0 (rough unused development rights on the lot)"),
    ("bldgclass", "PLUTO building class"),
    ("landuse", "PLUTO land use code"),
    ("yearbuilt", "PLUTO year built"),
    ("numfloors", "PLUTO floors"),
    ("owner_name", "PLUTO owner today (blank on synthetic rows on purpose)"),
    ("condo_unit_mapping", "direct / condo_unit_to_billing_lot / not_in_pluto"),
    ("dob_nb_filings", "DOB NOW New Building filings on the primary lot (same method as batch1)"),
    # price
    ("price", "Transaction amount. Air rights: price paid for the rights. Ground lease: ACRIS consideration = PV of the rent stream incl. renewals (transfer-tax basis); synthetic GL = PV of the simulated rent"),
    ("nominal_consideration", "Consideration under $10k (e.g. $10, $1) kept for reference"),
    ("comp_metric_value", "ENGINE-FACING value. Air rights = price. Ground lease = implied year-1 ground rent"),
    ("comp_metric_sf", "ENGINE-FACING SF. Air rights = rights SF. Ground lease = lot BSF"),
    ("comp_metric_per_bsf", "comp_metric_value / comp_metric_sf. Divide by the engine base fee $/BSF to get the implied multiple (AR ~0.5 prior; GL ~0.04 prior)"),
    ("sf", "Alias of comp_metric_sf (structure_comps.sf)"),
    ("price_per_sf", "Alias of comp_metric_per_bsf (structure_comps.price_per_sf)"),
    ("price_per_bsf", "Alias of comp_metric_per_bsf (Lotwise comp metric name)"),
    ("consideration_per_bsf", "Ground lease: ACRIS consideration / lot BSF (reference only)"),
    ("price_per_land_sf", "price / land_sf"),
    ("comp_usable", "TRUE if comp_metric_per_bsf > 0 and fit_weight > 0"),
    # air rights
    ("rights_sf_stated", "Air rights SF stated in the document"),
    ("rights_sf", "Rights SF used (stated, or derived = unused_bsf of the lot with most unused BSF when the doc conveys all excess rights)"),
    ("rights_sf_source", "stated / derived_all_unused_max_lot"),
    ("all_rights_language", "TRUE if the document conveys all unused/excess development rights"),
    ("transfer_mechanism", "ZLDA / zoning lot merger, landmark (74-79, 75-42), Grand Central (81-6x), Hudson Yards ERY (93-3x), Theater Subdistrict (81-74x), High Line (98), light and air easement"),
    ("granting_lot_unused_bsf_est", "Max unused_bsf among the document's lots (proxy for the granting lot)"),
    ("zr_sections", "Zoning Resolution sections cited in the OCR text"),
    # ground lease
    ("gl_class", "GL explicit ground lease / GLL ground-lease-like long leasehold"),
    ("lease_event", "new/memorandum, amendment/extension, assignment, termination, sublease"),
    ("leased_premises", "entire lot / condo unit(s)"),
    ("term_years_stated", "Term in years stated in the text (when found)"),
    ("expiration_year", "Latest expiration year found in the text"),
    ("years_remaining_at_deal", "expiration_year - deal_year"),
    ("ninety_nine_year_language", "TRUE if 99-year language appears"),
    ("stated_annual_rent", "Annual base rent stated in the document (rare: memoranda usually omit rent)"),
    ("purchase_option", "TRUE if a fee purchase option / ROFO is noted"),
    ("stated_rent_pct_of_land_value", "stated_annual_rent / est_land_value_fee_surface"),
    ("pv_term_years", "Term used to turn consideration (PV) into a year-1 rent"),
    ("pv_discount_rate_assumed", "110% of the federal long-term rate in the deal year (State transfer-tax practice; City rule unconfirmed)"),
    ("implied_yr1_rent_flat", "Year-1 ground rent implied by the consideration assuming flat rent over pv_term_years"),
    ("implied_yr1_rent_2pct_bumps", "Same, assuming 2%/yr escalations (lower starting rent)"),
    # prelim surface
    ("fee_surface_ppbsf_at_deal", "Smoothed fee $/BSF at the NTA and year (Lotwise batch1 Manhattan dev-site sales, graph-smoothed over NTA adjacency). Generation aid, NOT the engine base"),
    ("ratio_to_fee_surface", "comp_metric_per_bsf / fee_surface_ppbsf_at_deal (prelim multiple; official multiple comes from the calibration engine)"),
    ("ar_share_of_land_fee_surface", "Air rights: ratio_to_fee_surface (broker prior 0.50)"),
    ("rent_pct_of_land_fee_surface", "Ground lease: implied yr-1 rent / land value (broker prior 0.04)"),
    ("est_land_value_fee_surface", "fee_surface_ppbsf_at_deal x bsf"),
    ("engine_base_ppbsf", "EMPTY: fill with the Lotwise comps engine base (5 fee comps, 2 years before deal_date)"),
    ("implied_multiple", "EMPTY: comp_metric_per_bsf / engine_base_ppbsf, filled by calibration"),
    ("notes", "Review notes (real) or synthetic lineage"),
]
cols = [c for c, _ in COLS]
for c in cols:
    if c not in A:
        A[c] = None
A = A[cols].sort_values(["structure", "is_synthetic", "deal_date"]).reset_index(drop=True)


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is pd.NaT:
        return None
    return v


records = [{k: clean(v) for k, v in r.items()} for r in A.to_dict("records")]
db_rows = [{"structure": r["structure"], "source": "synthetic" if r["is_synthetic"] else "acris_review", "source_ref": r["comp_id"],
            "bbl": r["primary_bbl"], "address": r["address"], "nta_code": r["nta_code"], "deal_date": r["deal_date"],
            "price": r["comp_metric_value"], "sf": r["comp_metric_sf"], "price_per_sf": r["comp_metric_per_bsf"], "implied_multiple": None,
            "verified": bool(r["verified"]), "verified_by": "ocr-review" if r["verified"] else None,
            "lat": r["lat"], "lon": r["lon"],
            "notes": ("SYNTHETIC. " if r["is_synthetic"] else "") + ("GL price = implied yr-1 rent, sf = lot BSF. " if r["structure"] == "ground_lease" else "") + (r["notes"] or "")}
           for r in records if r["comp_usable"]]

BENCH = [
    {"structure": "air_rights", "convention": "Broker default: air rights trade at ~50% of land value per BSF", "value": 0.5,
     "evidence": "Published range roughly 20%-65% of land value; city-commissioned 2013 Midtown East appraisal used 65%; prime Manhattan $300-$600+/BSF",
     "sources": "nyrej.com (The Price of Air, Lipton & Levine); commercialobserver.com 2026-01 air rights; aptcnet.com Midtown East; therealdeal.com 2017 Midtown East estimates"},
    {"structure": "ground_lease", "convention": "Initial ground rent as % of land value (modern institutional, with ~2%/yr bumps)", "value": 0.035,
     "evidence": "Safehold: first-year yield ~3%-3.5% of ground value with 2% annual escalators (portfolio cash yield ~3.8%)",
     "sources": "ir.safeholdinc.com investor materials; Safehold 2026 earnings call transcript"},
    {"structure": "ground_lease", "convention": "Initial / reset ground rent as % of land value (traditional Manhattan leases)", "value": 0.05,
     "evidence": "Reset clauses typically 5%-6% of then fair market land value; Manhattan examples at 6% (Excelsior, Paul Weiss hypothetical)",
     "sources": "paulweiss.com NYLJ 2009-12-30; rosenbergestis.com NYLJ; habitatmag.com 2014; law.com NYLJ 2019 reset provisions"},
    {"structure": "ground_lease", "convention": "LOTWISE PRIOR (user decision 2026-11-19): year-1 ground rent = 4% of land value", "value": 0.04,
     "evidence": "Audited real comps: consideration (PV of rent) converted to yr-1 rent gives a median 3.9% of land value (IQR 1.9%-7.7%), consistent with 4%",
     "sources": "this dataset (31 audited ground leases)"},
    {"structure": "air_rights", "convention": "LOTWISE PRIOR (user decision 2026-11-19): air rights = 50% of land $/BSF", "value": 0.5,
     "evidence": "Audited real comps sit at a median 1.03x the batch1 fee surface; the fee surface (vacant-land sales, narrow-street FAR, no bonuses) likely understates Midtown/Chelsea land, so re-check against the engine base",
     "sources": "this dataset (76 audited air rights transfers)"},
]
GEN = {
    "generated": str(date.today()), "version": "v2 (audited real set, 4% GL / 50% AR priors)", "seed": 20261119,
    "synthetic_per_real": 2, "total_multiple_of_real": 3,
    "nta_estimate": "per NTA log level = own comps (fit_weight) + neighbour pull (1 comp per adjacent link) + broker prior counted as 3 comps",
    "placement": "own NTA 35%, adjacent NTA 40%, anywhere 25% (weighted toward NTAs with real deals and their neighbors)",
    "lot_rules": "air rights: lot with unused_bsf >= simulated rights SF (relaxed to 50% if needed); ground lease: commercial/office/hotel/mixed/vacant classes, lot >= 2,000 SF; no BBL reused within a structure",
    "date_rule": "parent date + N(0, 420 days), clipped to 2016-01-04..2026-11-13",
    "price_rule": "log ratio = w x parent log ratio + (1-w) x (prior-shrunk NTA estimate + smooth NTA random field) + noise (0.9 x real within-NTA sd); w = 0.45 same NTA / 0.30 adjacent / 0 elsewhere or program/public parents. AR price = ratio x fee surface x rights SF. GL yr-1 rent = ratio x fee surface x lot BSF; consideration = PV of flat rent at 110% of the federal LT rate over the term",
    "field_sd": QA["field_sd"], "anchor": QA["anchor"], "k_prior": QA["k_prior"], "estimates": QA["est"], "qa": QA["qa"],
}

out_json = {
    "meta": {"title": "Lotwise structure comps: Manhattan ground leases and air rights (real OCR-verified + 2x synthetic)",
             "built": str(date.today()), "rows": len(records), "usable_rows": len(db_rows),
             "real_rows": int((~A.is_synthetic).sum()), "synthetic_rows": int(A.is_synthetic.sum()),
             "comp_metric_note": "comp_metric_per_bsf is comparable to fee $/BSF: implied_multiple = comp_metric_per_bsf / engine_base_ppbsf (AR prior 0.50 = share of land; GL prior 0.04 = yr-1 rent / land value)",
             "picker_rules_context": "5 fee comps always + up to 3 same-structure comps within 1 mile; all comps dated within the 2 years before the deal/valuation date"},
    "data_dictionary": [{"field": c, "description": d} for c, d in COLS],
    "comps": records,
    "excluded_real": [{k: clean(v) for k, v in r.items()} for r in EX[[c for c in ("comp_id", "structure", "source_doc_id", "crfn", "doc_type", "deal_date", "nta_code", "nta_name", "primary_bbl", "address", "price", "decision", "reason", "grantor_lessor", "grantee_lessee", "notes", "lat", "lon") if c in EX]].to_dict("records")],
    "structure_comps_rows": db_rows,
    "nta_summary": [{k: clean(v) for k, v in r.items()} for r in NTA.to_dict("records")],
    "nta_adjacency": ADJ,
    "benchmarks": BENCH,
    "generation": GEN,
}
json.dump(out_json, open(f"{OUT}/lotwise_structure_comps_manhattan.json", "w"), indent=1, default=str)

# ---------------------------------------------------------------- xlsx
wb = Workbook()
H = Font(bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="1F3864"); SYN = PatternFill("solid", fgColor="F3F0FA")


def sheet(name, df, money=(), widths=None, shade_syn=False):
    ws = wb.create_sheet(name)
    ws.append(list(df.columns))
    for r in df.itertuples(index=False):
        ws.append([clean(v) if not isinstance(v, (list, dict)) else json.dumps(v) for v in r])
    for c in ws[1]:
        c.font = H; c.fill = HF; c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, c in enumerate(df.columns, 1):
        L = get_column_letter(i)
        ws.column_dimensions[L].width = (widths or {}).get(c, 14 if len(c) < 14 else min(len(c) + 2, 28))
        fmt = '"$"#,##0' if c in money else ('#,##0' if c in ("bsf", "bsf_wide", "bsf_qah", "land_sf", "bldgarea", "unused_bsf", "sf", "rights_sf", "rights_sf_stated", "granting_lot_unused_bsf_est", "est_land_value_fee_surface") else None)
        if fmt:
            for cell in ws[L][1:]:
                cell.number_format = fmt
    if shade_syn and "is_synthetic" in df.columns:
        j = list(df.columns).index("is_synthetic")
        for row in ws.iter_rows(min_row=2):
            if row[j].value:
                for cell in row:
                    cell.fill = SYN
    ws.freeze_panes = "C2"; ws.auto_filter.ref = ws.dimensions
    return ws


MONEY = {"price", "nominal_consideration", "comp_metric_value", "price_per_land_sf", "stated_annual_rent", "consideration_per_bsf",
         "implied_yr1_rent_flat", "implied_yr1_rent_2pct_bumps", "fee_surface_ppbsf_at_deal", "est_land_value_fee_surface", "engine_base_ppbsf"}
ws = wb.active; ws.title = "README_Key"
q = QA["qa"]
lines = [
    ["Lotwise structure comps: Manhattan ground leases and air rights"],
    [f"Built {date.today()} (v2). Real rows = only the audited valuation-grade comps from the ACRIS PDFs you supplied (new ground leases, priced air rights transfers). Synthetic rows (shaded) are fictional deals on real Manhattan lots, 2 per real row, so the set is 3x the audited real data. Excluded real docs and why are on Excluded_Real."],
    [""],
    ["Sheet", "What it holds"],
    ["Structure_Comps", "All rows, both structures, Lotwise lot fields + structure-specific fields"],
    ["Air_Rights / Ground_Leases", "Same rows split by structure"],
    ["DB_structure_comps", "Usable rows shaped exactly like the app's structure_comps table (load-ready; GL price = implied yr-1 rent, sf = lot BSF)"],
    ["Excluded_Real", "Every real doc that is NOT a valuation comp, with the reason (assignments, terminations, unit leases, NYCHA PACT, telecom, unpriced, easements ...)"],
    ["NTA_Summary", "Per NTA 2020: kept/excluded/synthetic counts, real median, prelim NTA estimate shrunk toward the 50% / 4% priors, adjacent NTAs"],
    ["NTA_Adjacency", "NTA 2020 neighbor pairs used for smoothing and synthetic placement"],
    ["Benchmarks", "Broker conventions (air rights ~0.5 of land; ground rent 3.5%-6% of land value) with sources"],
    ["Generation_QA", "How synthetic rows were made and how their distribution compares with the real rows"],
    ["Data_Dictionary", "Every column"],
    [""],
    ["Key counts", "Real", "Synthetic", "All"],
    ["Air rights rows", q["ar_real"]["records"], q["ar_all"]["records"] - q["ar_real"]["records"], q["ar_all"]["records"]],
    ["Air rights median share of land (fee surface)", q["ar_real"]["median_ratio_to_fee_surface"], q["ar_synthetic"]["median_ratio_to_fee_surface"], q["ar_all"]["median_ratio_to_fee_surface"]],
    ["Ground lease rows", q["gl_real"]["records"], q["gl_all"]["records"] - q["gl_real"]["records"], q["gl_all"]["records"]],
    ["Ground lease usable (yr-1 rent + BSF)", q["gl_real"]["usable"], q["gl_all"]["usable"] - q["gl_real"]["usable"], q["gl_all"]["usable"]],
    ["Ground lease median yr-1 rent % of land (fee surface)", q["gl_real"]["median_ratio_to_fee_surface"], q["gl_synthetic"]["median_ratio_to_fee_surface"], q["gl_all"]["median_ratio_to_fee_surface"]],
    ["Real docs excluded", len(EX), "", ""],
    [""],
    ["How the engine should read these", "comp_metric_per_bsf / engine base fee $/BSF (5 fee comps, 2 years before deal_date) = implied multiple. Air rights: $ per SF of rights, prior 0.50. Ground lease: implied year-1 rent per lot BSF, prior 0.04 (the ACRIS consideration is the PV of rent, converted at 110% of the federal LT rate)."],
    ["Do not mix up", "fee_surface_ppbsf_at_deal, ratio_to_fee_surface and the NTA prelim estimates use a smoothed batch1 fee surface, not the engine's comps base. engine_base_ppbsf and implied_multiple are left empty for the calibration run."],
    ["fit_weight", "include 1.0, include_modified 0.5, program pricing (Hudson Yards ERY, Grand Central, Theater) and public landlords (BPCA, MTA) 0.25, 4 Charles St rent check 0."],
    ["Synthetic rows", "Use for training and UI testing only. They sit on real BBLs with real PLUTO attributes but the transactions are invented; owner_name is blank on them on purpose. Filter is_synthetic = FALSE for anything client-facing."],
]
for l in lines:
    ws.append(l)
ws["A1"].font = Font(bold=True, size=14)
for r in (4, 14):
    for c in ws[r]:
        c.font = Font(bold=True)
ws.column_dimensions["A"].width = 42; ws.column_dimensions["B"].width = 110
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")

sheet("Structure_Comps", A, MONEY, shade_syn=True)
sheet("Air_Rights", A[A.structure == "air_rights"].drop(columns=[c for c in cols if c in ("gl_class", "lease_event", "leased_premises", "term_years_stated", "expiration_year", "years_remaining_at_deal", "ninety_nine_year_language", "stated_annual_rent", "purchase_option", "stated_rent_pct_of_land_value", "pv_term_years", "pv_discount_rate_assumed", "implied_yr1_rent_flat", "implied_yr1_rent_2pct_bumps", "consideration_per_bsf", "rent_pct_of_land_fee_surface")]), MONEY, shade_syn=True)
sheet("Ground_Leases", A[A.structure == "ground_lease"].drop(columns=["rights_sf_stated", "rights_sf", "rights_sf_source", "all_rights_language", "transfer_mechanism", "granting_lot_unused_bsf_est", "zr_sections", "ar_share_of_land_fee_surface"]), MONEY, shade_syn=True)
sheet("DB_structure_comps", pd.DataFrame(db_rows), {"price", "price_per_sf"})
sheet("Excluded_Real", pd.DataFrame(out_json["excluded_real"]), {"price"}, widths={"reason": 70, "notes": 60, "grantor_lessor": 40, "grantee_lessee": 40})
sheet("NTA_Summary", NTA, {"fee_surface_ppbsf_2025"})
sheet("NTA_Adjacency", pd.DataFrame([{"nta_code": a, "adjacent_nta": b} for a, bs in ADJ.items() for b in bs]))
sheet("Benchmarks", pd.DataFrame(BENCH), widths={"convention": 50, "evidence": 80, "sources": 70})
gq = [{"metric": f"{k}.{m}", "value": json.dumps(v) if isinstance(v, dict) else v} for k, d in QA["qa"].items() for m, v in d.items()]
gq += [{"metric": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v} for k, v in GEN.items() if k not in ("qa",)]
sheet("Generation_QA", pd.DataFrame(gq), widths={"metric": 40, "value": 120})
sheet("Data_Dictionary", pd.DataFrame(COLS, columns=["field", "description"]), widths={"field": 30, "description": 130})
wb.save(f"{OUT}/Lotwise_Structure_Comps_Manhattan.xlsx")
print(len(records), "rows;", len(db_rows), "usable;", f"{OUT}/Lotwise_Structure_Comps_Manhattan.xlsx")
