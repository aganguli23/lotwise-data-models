# Lotwise structure comps (Manhattan + Brooklyn ground leases and air rights), v4 (real deals only)

**v4 (2026-12-02): Brooklyn added.** `lotwise_structure_comps_mn_bk.json` / `Lotwise_Structure_Comps_Manhattan_Brooklyn.xlsx`
are what both apps load now: the 161 v3 Manhattan rows unchanged plus 36 Brooklyn rows (18 ground leases, 18 air rights
transfers), 197 real deals, 0 synthetic. Brooklyn source: `Brooklyn PDFs.xlsx` (documents dated 2022 on) and the PDFs in the
Drive folder ACRIS Files Batch 2 (539 PDFs). Every Brooklyn document with a dollar amount (43 memoranda of lease, 23
development rights) was OCR'd and judged by hand (`brooklyn/judgments_bk.json`); the 417 $0 documents were OCR'd and
scanned for a stated rent or price (two hits, neither a ground lease). 27 priced Brooklyn deals were kept out, with
reasons in the `Brooklyn_Audit` sheet: NYCHA PACT and HDFC leases, assignments, subleases, space and unit leases, an
affiliated master lease, building-value leases, four considerations under 0.5% of the lot's land value, and air rights
deals with no SF or under 500 SF. The "too small" and "implausible $/SF" checks use the app's own engine (fee $/BSF of the
lot on the deal date). Air rights rows sit on the granting lot (party one's lot in PLUTO, never the buyer's).
`scripts/build_v4_mn_bk.py` rebuilds v4; `brooklyn/acris_api_bk.json` is the ACRIS API pull it reads.

**v4.1 (2026-12-03): 5 Brooklyn deals from Traded.** A check of Traded's development lease and air rights articles
against ACRIS found no Manhattan deal our method missed (the misses were assignments, unrecorded or under-contract deals,
or loans), and five Brooklyn ones worth adding, listed in `brooklyn/traded_deals.json` (no PDF read: price, date and SF
from the article, or the ACRIS amount): 358 Flatbush air rights (recorded as AGMT, not DEVR), the 673-695 Fulton and 1601
Dekalb ground leases (Traded price read as total rent over 99 years, since as a present value it gives year-1 rent of
20-38% of land value), 225 Seigel ground lease and 543 Nostrand air rights (both not in ACRIS yet). 202 real rows.

The v3 Manhattan-only files below are kept as they were.

v2 built 2026-11-19. v3 built 2026-11-23 from the updated ACRIS download: synthetic comps removed, new real ground leases added. Hand this folder to the app chat to load `structure_comps`, train the comps picker, and run calibration.

## Files

| File | What it is |
|---|---|
| `Lotwise_Structure_Comps_Manhattan.xlsx` | Master workbook (README_Key, Structure_Comps, Air_Rights, Ground_Leases, DB_structure_comps, Excluded_Real, NTA_Summary, NTA_Adjacency, Benchmarks, Generation_QA, Data_Dictionary) |
| `lotwise_structure_comps_manhattan.json` | Same data: `meta`, `data_dictionary`, `comps`, `structure_comps_rows` (load-ready), `excluded_real`, `nta_summary`, `nta_adjacency`, `benchmarks`, `generation` |
| `Lotwise_Structure_Comps_Audit.xlsx`, `structure_comps_audit.json` | Include / include_modified / exclude decision for all 400 real OCR'd docs, with reasons. The json is the curated decision file the build reads |
| `scripts/` | `build_structure_comps.py` → `write_outputs.py`; `audit_real_comps.py` produced the decision file |

## What is in it (v3)

- **Real only: 161 rows.** 76 air rights transfers (unchanged from v2) and 85 ground leases (32 in v2). The 214 synthetic rows
  are gone from the json, the workbook and both app databases. The v2 files are kept in `v2_with_synthetic/`.
- New ground leases come from the 2026-11-23 download (1,137 more PDFs). Every lease document with a dollar amount was read
  and judged; the judgments are in `judgments_v3.json` ([class, annual rent, note]). They go through the same audit rules as
  v2, plus rules for subleases, NYCHA PACT and HDFC deals, related-party and campus leases, building-value leases, public
  landlords (weight 0.25) and considerations too small for the whole lot (implied rent under 0.5% of land value).
  Assignments, terminations, condo-unit leases, telecom and residential unit transfers stay out. All 400 v2 decisions are unchanged.
- Lots that became condos after the deal use the block's condo billing lot for BSF (weight 0.5, flagged "verify the land area").
- `scripts/build_v3_real_only.py` rebuilds v3 from the v2 real rows plus `judgments_v3.json`.
- `PDFS_Bronx_Brooklyn_Queens.xlsx`: the same three ACRIS document types for the Bronx, Brooklyn and Queens, built from the
  ACRIS API with the Manhattan sheet's rule (recorded 2016 or later, one row per document, first lot in the borough). Y/N blank.

## How the engine should read a row

`comp_metric_per_bsf / engine_base_ppbsf = implied multiple`, where the base is the comps engine's fee $/BSF (5 fee comps, 2 years before `deal_date`).

- **Air rights:** `comp_metric_value` = price, `comp_metric_sf` = rights SF. Broker prior 0.50.
- **Ground lease:** `comp_metric_value` = implied year-1 rent, `comp_metric_sf` = lot BSF. Broker prior 0.04. The ACRIS consideration (`price`) is the PV of the rent stream incl. renewals; it was converted to year-1 rent at 110% of the federal long-term rate over `pv_term_years` (flat rent; a 2%-bump variant is in `implied_yr1_rent_2pct_bumps`).
- `DB_structure_comps` / `structure_comps_rows` already use these semantics (`price`, `sf`, `price_per_sf`), so `devsite.sway_for` works unchanged.
- `fit_weight`: include 1.0, include_modified 0.5, program pricing (Hudson Yards ERY, Grand Central, Theater Subdistrict) and public landlords (BPCA, MTA) 0.25.
- `engine_base_ppbsf` and `implied_multiple` are empty on purpose: the calibration run fills them.

## Prelim NTA levels (generation aid, not the final multiples)

`NTA_Summary` has `ar_prelim_nta_share_of_land` and `gl_prelim_nta_rent_pct_of_land`: each NTA's real comps (weighted) plus a pull from adjacent NTAs plus the broker prior counted as 3 comps. They are measured against a smoothed batch1 fee surface, not the engine base. Real air rights sit around 1.0x that surface, so expect the engine-based multiples to differ. Ground leases land on 3.9% (real) vs the 4% prior.

## Picker rules (context for the app)

Always 5 fee comps. Add up to 3 same-structure comps within 1 mile. Every comp must be dated within the 2 years before the sale or valuation date.

## Re-run

```bash
python scripts/build_structure_comps.py <scratch> .. ../../.env .
python scripts/write_outputs.py <scratch> .
```

The scratch folder holds the OCR text, the ACRIS API pull, PLUTO and NTA geometry from this session; it is temporary, so re-pull those inputs before re-running from a new session.
