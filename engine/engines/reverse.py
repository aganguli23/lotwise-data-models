"""Reverse valuation (comp calibration engine): value a property that already sold, using only comps that sold
BEFORE it (its own sale excluded), then solve for the multiple that reproduces the actual price.

  all-in implied multiple     = actual price / (our land $/BSF x BSF)
  implied NTA multiple        = all-in / current structure factor      (use for fee deals to set NTA multiples)
  implied structure factor    = all-in / current NTA multiple          (use for ground-lease / air-rights deals)"""
from . import params
from .devsite import STRUCTURES, fee_ppbsf


def reverse_value(subject: dict, sale_price: float, sale_date: str | None, sf_override: float | None = None,
                  structure: str | None = None) -> dict:
    b = fee_ppbsf(subject, as_of=sale_date, exclude_bbl=subject.get("bbl"))
    chosen, meta = b["chosen"], b["meta"]
    bsf = float(sf_override or subject.get("bsf") or 0)
    unadjusted = b["fee_ppbsf"] * bsf
    all_in = sale_price / unadjusted if unadjusted else None
    nta_mult, _ = params.nta_multiple(subject.get("nta_code"))
    implied = {}
    for s in STRUCTURES:
        sf, _ = params.structure_factor(s)
        implied[s] = {"all_in_multiple": round(all_in, 4) if all_in else None,
                      "implied_nta_multiple": round(all_in / sf, 4) if all_in and sf else None,
                      "implied_structure_factor": round(all_in / nta_mult, 4) if all_in and nta_mult else None,
                      "current_nta_multiple": nta_mult, "current_structure_factor": sf}
    return {"base_ppbsf": round(b["fee_ppbsf"], 2), "bsf_used": bsf, "unadjusted_value": round(unadjusted),
            "spread_log": b["spread"], "structure": structure, "versions": {"engine": "reverse-v1", **meta},
            "comps": [{k: c.get(k) for k in ("sale_id", "sale_date", "primary_bbl", "nta_code", "zonedist1", "comp_ppbsf",
                                             "normalized_ppbsf", "weight", "distance_km", "reason")} for c in chosen],
            "implied": implied}
