"""Lotwise final_simple valuation rules: how the fitted model (lotwise_model.py) values one lot, and the decision.

Inputs are plain dicts the app reads from its database (see INTEGRATION.md); nothing here touches a database or a
package beyond the standard library.

  value_lot(lot, sales, nta_levels, structure_deals, as_of, asking) ->
      {"fee": {...}, "ground_lease": {...}, "air_rights": {...}}

1. Land $/BSF (fee). Candidate comps: development-site sales in the lot's borough, sold in the 2 years before the
   valuation date with an NB/DM permit filed before it, frontage at least 25 ft and 0.5x-2x the lot's, inside a search
   box that grows 0.015 -> 0.03 -> 0.06 degrees until it holds 25 sales, and in the lot's market segment (k-means). If
   fewer than 5 qualify: the frontage band loosens, then the window grows to 3 and 5 years, then a wider box, then the
   next-nearest segments are added. The fitted regression scores each candidate; the top 5 are the comps and their
   weighted average $/BSF is the land value. Value = land $/BSF x buildable SF.
2. Air rights and ground lease. The fitted multiple (default 50% / 4%, shifted per NTA and by lot features, capped)
   converts land value; up to 3 real deals of the same kind within 1 mile and 2 years then sway it (Manhattan and
   Brooklyn only). Air rights are valued on all unused buildable SF unless a size is given.
3. Decision. Each asking price is compared with the estimate: more than 15% above is "Above market", more than 15%
   below is "Below market", anything in between is "In line with market".
"""
import math
from datetime import date

import lotwise_model as M

COMP_K = 5
WINDOW_YEARS = 2
FALLBACK_YEARS = [3, 5]
MIN_CANDIDATES = 25
BOXES = (0.015, 0.03, 0.06)        # search box half-widths in degrees (0.06 is about 5 km)
WIDE_BOXES = (0.12, 0.25)          # last resort only, still the lot's borough
STRUCTURE_BOROUGHS = ("1", "3")     # air rights and ground lease cover Manhattan and Brooklyn lots
VERDICT_BAND = 0.15                 # asking within +-15% of the estimate is "in line with market"


# ---------------------------------------------------------------- helpers
def haversine_km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def months_back(d, months):
    y, m = d.year, d.month - months
    while m <= 0:
        m += 12
        y -= 1
    last = [31, 29 if y % 4 == 0 and (y % 100 or y % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return date(y, m, min(d.day, last))


def zoning_family(code):
    code = (code or "").upper()
    if "/" in code:
        return "Mixed use (M/R)"
    return {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}.get(code[:1], "Other/Unknown")


def num(v, default=0.0):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def frontage_band(lot, widen):
    front = num(lot.get("lotfront"))
    if not front or widen >= 2:
        return 25.0, 1e9
    lo, hi = ((0.5, 2.0), (1 / 3, 3.0))[widen]
    return max(25.0, front * lo), front * hi


def pair_features(lot, c, as_of):
    """The 13 comp-vs-lot differences the regression was fitted on."""
    s_bsf, c_bsf = max(num(lot.get("bsf"), 1), 1), max(num(c.get("bsf"), 1), 1)
    s_ped, c_ped = num(lot.get("ped_count")), num(c.get("ped_count"))
    lvl_s, lvl_c = lot.get("nta_level"), c.get("nta_level")
    return {
        "dist_km": haversine_km(lot["lat"], lot["lon"], c["lat"], c["lon"]),
        "years_before": (as_of - c["sale_date"]).days / 365.25,
        "log_bsf_ratio": abs(math.log(c_bsf / s_bsf)),
        "far_diff": abs(num(c.get("max_far")) - num(lot.get("max_far"))),
        "log_front_ratio": abs(math.log(max(num(c.get("lotfront"), 1), 1) / max(num(lot.get("lotfront"), 1), 1))),
        "same_nta": 1.0 if lot.get("nta_code") and lot.get("nta_code") == c.get("nta_code") else 0.0,
        "same_family": 1.0 if zoning_family(lot.get("zonedist1")) == (c.get("zoning_family") or zoning_family(c.get("zonedist1"))) else 0.0,
        "log_nta_level_ratio": abs(math.log(lvl_c / lvl_s)) if lvl_c and lvl_s else 1.0,
        "subway_diff_km": abs(num(c.get("subway_dist_m")) - num(lot.get("subway_dist_m"))) / 1000,
        "log_ped_ratio": abs(math.log((c_ped + 100) / (s_ped + 100))),
        "permit_lag_years": ((c["first_permit_date"] - c["sale_date"]).days / 365.25) if c.get("first_permit_date") else 5.0,
        "cand_vacant": 1.0 if str(c.get("bldgclass_at_sale") or "").startswith("V") else 0.0,
        "lots_in_sale": num(c.get("lots_in_sale"), 1),
    }


# ---------------------------------------------------------------- 1. land $/BSF
def pick_comps(lot, sales, nta_levels, as_of):
    """The 5 comps and the land $/BSF. `sales`: the borough's model-usable sales (any date before as_of)."""
    lot = dict(lot, nta_level=nta_levels.get(lot.get("nta_code")), zoning_family=zoning_family(lot.get("zonedist1")))
    seg = M.segment(lot["profile_vec"]) if lot.get("profile_vec") else None
    gates = [M.SEGMENT_ORDER[seg][:k] for k in range(1, len(M.SEGMENT_ORDER[seg]) + 1)] if seg is not None else [None]
    plan = [(WINDOW_YEARS, w, False) for w in (0, 1, 2)] + [(y, 2, False) for y in FALLBACK_YEARS] + [(FALLBACK_YEARS[-1], 2, True)]
    base = [s for s in sales if s["sale_date"] < as_of and s.get("first_permit_date") and s["first_permit_date"] < as_of
            and s.get("primary_bbl") != lot.get("bbl")]
    cands, window = [], WINDOW_YEARS
    for gate in gates:
        for yrs, wf, wide in plan:
            start = months_back(as_of, int(round(yrs * 12)))
            lo, hi = frontage_band(lot, wf)
            pool = [s for s in base if s["sale_date"] >= start and lo <= num(s.get("lotfront")) <= hi
                    and (gate is None or s.get("segment") in gate)]
            for box in BOXES + (WIDE_BOXES if wide else ()):
                cands = [s for s in pool if abs(s["lat"] - lot["lat"]) <= box and abs(s["lon"] - lot["lon"]) <= box * 1.3]
                if len(cands) >= MIN_CANDIDATES:
                    break
            window = yrs
            if len(cands) >= COMP_K:
                break
        if len(cands) >= COMP_K:
            break
    scored = []
    for c in cands:
        c = dict(c, nta_level=nta_levels.get(c.get("nta_code")))
        f = pair_features(lot, c, as_of)
        scored.append((M.comp_score(f), c, f))
    scored.sort(key=lambda t: t[0], reverse=True)
    top = scored[:COMP_K]
    if not top:
        return {"ok": False, "message": "No comparable development-site sales found for this lot."}
    w = M.comp_weights([s for s, _, _ in top])
    logs = [math.log(max(num(c["price_per_bsf"]), 1)) for _, c, _ in top]
    mu = sum(a * b for a, b in zip(w, logs))
    spread = math.sqrt(sum(a * (b - mu) ** 2 for a, b in zip(w, logs)))
    comps = [{"sale_id": c["sale_id"], "bbl": c.get("primary_bbl"), "sale_date": str(c["sale_date"]), "nta_code": c.get("nta_code"),
              "price_per_bsf": round(num(c["price_per_bsf"]), 2), "bsf": round(num(c.get("bsf"))), "distance_km": round(f["dist_km"], 2),
              "weight": round(wi, 3)} for (_, c, f), wi in zip(top, w)]
    return {"ok": True, "land_ppbsf": math.exp(mu), "spread": spread, "comps": comps, "segment": seg,
            "window_years": window, "candidates": len(cands)}


# ---------------------------------------------------------------- 2. air rights / ground lease
def near_deals(lot, structure, deals, as_of):
    """Up to 3 real deals of this kind within 1 mile and 2 years, best first (nearer, newer, better documented)."""
    R = M.STRUCTURE_RULES
    start = as_of.toordinal() - int(365.25 * R["window_years"])
    out = []
    for r in deals:
        if r["structure"] != structure or not (start <= r["deal_date"].toordinal() < as_of.toordinal()) or r.get("bbl") == lot.get("bbl"):
            continue
        d = haversine_km(lot["lat"], lot["lon"], r["lat"], r["lon"])
        if d > R["max_km"]:
            continue
        yrs = (as_of - r["deal_date"]).days / 365.25
        s_bsf, c_bsf = max(num(lot.get("bsf"), 1), 1), max(num(r.get("lot_bsf"), 1), 1)
        score = (-1.2 * d - 0.35 * yrs - 0.3 * abs(math.log(c_bsf / s_bsf)) - 0.1 * abs(num(r.get("max_far")) - num(lot.get("max_far")))
                 + 0.3 * (1.0 if r.get("nta_code") and r.get("nta_code") == lot.get("nta_code") else 0.0)
                 + 0.2 * (1.0 if zoning_family(r.get("zonedist1")) == zoning_family(lot.get("zonedist1")) else 0.0)
                 + 0.8 * num(r.get("fit_weight")) - 0.2 * abs(num(r.get("subway_dist_m")) - num(lot.get("subway_dist_m"))) / 1000)
        out.append((score, dict(r, distance_km=round(d, 3))))
    out.sort(key=lambda t: t[0], reverse=True)
    return [r for _, r in out[: int(R["k"])]]


def structure_per_unit(structure, land_ppbsf, multiple, near):
    """Blend the nearby deals' own $/SF (weighted by documentation quality) with land $/BSF x multiple."""
    k = float(M.STRUCTURE_RULES["anchor_k"][structure])
    anchor = land_ppbsf * multiple
    pts = [(num(r["fit_weight"]), math.log(num(r["comp_metric_value"]) / num(r["comp_metric_sf"]))) for r in near]
    tw = sum(w for w, _ in pts)
    per = math.exp((sum(w * l for w, l in pts) + k * math.log(anchor)) / (tw + k)) if anchor > 0 else 0.0
    return anchor, per, (tw / (tw + k) if near else 0.0)


# ---------------------------------------------------------------- 3. the decision
def verdict(estimate, asking):
    if not asking or not estimate:
        return None
    gap = asking / estimate - 1
    if gap > VERDICT_BAND:
        label = "Above market"
    elif gap < -VERDICT_BAND:
        label = "Below market"
    else:
        label = "In line with market"
    return {"label": label, "asking": round(asking), "gap_pct": round(gap * 100, 1), "band_pct": round(VERDICT_BAND * 100)}


# ---------------------------------------------------------------- everything for one lot
def value_lot(lot, sales, nta_levels, structure_deals, as_of, asking=None, air_rights_sf=None):
    """`asking`: {"fee": $, "ground_lease": $/yr, "air_rights": $} (any may be missing)."""
    asking = asking or {}
    fee = pick_comps(lot, sales, nta_levels, as_of)
    if not fee["ok"]:
        return {"fee": fee}
    bsf = num(lot.get("bsf"))
    band = min(max(fee["spread"], 0.10), 0.50)
    value = fee["land_ppbsf"] * bsf
    out = {"fee": {"ok": True, "land_ppbsf": round(fee["land_ppbsf"], 2), "bsf": round(bsf), "value": round(value),
                   "low": round(value * math.exp(-band)), "high": round(value * math.exp(band)), "comps": fee["comps"],
                   "window_years": fee["window_years"], "verdict": verdict(value, asking.get("fee"))}}
    for s in ("ground_lease", "air_rights"):
        if str(lot.get("bbl", ""))[:1] not in STRUCTURE_BOROUGHS:
            out[s] = {"ok": False, "message": "Ground lease and air rights cover Manhattan and Brooklyn lots for now."}
            continue
        mult = M.structure_multiple(s, lot.get("nta_code"), dict(lot, zoning_family=zoning_family(lot.get("zonedist1"))))
        near = near_deals(lot, s, structure_deals, as_of)
        anchor, per, share = structure_per_unit(s, fee["land_ppbsf"], mult, near)
        if s == "air_rights":
            unused = max(bsf - num(lot.get("bldgarea")), 0.0)
            qty = float(air_rights_sf) if air_rights_sf else unused
        else:
            qty = bsf
        v = per * qty
        b = float(M.STRUCTURE_RULES["band_log"][s]) * (0.85 if near else 1.15)
        out[s] = {"ok": qty > 0, "multiple": round(mult, 4), "per_unit": round(per, 2), "quantity_sf": round(qty), "value": round(v),
                  "low": round(v * math.exp(-b)), "high": round(v * math.exp(b)), "nearby_deals": len(near),
                  "deals_share": round(share, 2), "verdict": verdict(v, asking.get(s)),
                  "message": None if qty > 0 else "No unused buildable SF on this lot, so there are no air rights to value."}
    return out
