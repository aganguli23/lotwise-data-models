"""Development-site engine.

  land $/BSF      = average of 4 to 8 comparable site sales within 1.5 miles, each adjusted for how it differs (land.py)
  fee value       = land $/BSF x lot BSF
  air rights      = blended $/rights SF x rights SF being sold
  ground lease    = blended lease value $/BSF x lot BSF                                  -> total value of the lease (present value of all rent)
  blended $/SF    = fit-weighted geometric blend of up to 3 real same-structure deals within 1 mile and 2 years with the
                    anchor "land $/BSF x NTA structure multiple", which counts as anchor_k deals (settings.structure_rules)

- Comps are commercial development site sales (no 1 or 2 family homes) from the 5 years before the valuation date, recent ones counting more.
- Structure multiples come from calibration on real Manhattan and Brooklyn comps (nta_structure_multiples), shrunk toward the broker
  priors (air rights 0.50, ground lease 0.60) and toward adjacent NTAs. Ground lease and air rights cover Manhattan and Brooklyn.
- Synthetic comps never enter a seller's valuation. The blend weights were tuned by leave-one-out backtests.
"""
import math
from datetime import date, timedelta

from .. import db
from ..property_lookup import haversine_m
from . import comps as C
from . import land, params
from .ranker import softmax_weights
from .structure_ranker import get_structure_ranker

STRUCTURES = ("fee", "ground_lease", "air_rights")
LABEL = {"fee": "Fee sale", "air_rights": "Air rights sale", "ground_lease": "Ground lease"}
STRUCTURE_ONLY = ("ground_lease", "air_rights")
STRUCTURE_BOROUGHS = ("1", "3")   # Manhattan and Brooklyn have real ground lease / air rights deals


def covers_structures(subject: dict) -> bool:
    return str(subject.get("bbl") or "")[:1] in STRUCTURE_BOROUGHS


def _sale_rows(sale_ids: list[str]) -> list[dict]:
    return db.all("SELECT * FROM dev_site_sales WHERE sale_id = ANY(%s) AND lat IS NOT NULL AND price_per_bsf > 0", (list(sale_ids),)) if sale_ids else []


def pick_comps(subject: dict, as_of: str | None = None, exclude_sale_ids=(), add_sale_ids=(),
               exclude_bbl: str | None = None, site: dict | None = None) -> tuple[list[dict], dict]:
    """The 4 to 8 best comps (land.pool, land.choose), plus any the seller added."""
    t = date.fromisoformat(as_of) if as_of else date.today()
    s = site or land.site(subject, t)
    cands = land.pool(subject, t, exclude_bbl, exclude_sale_ids)
    extra = _sale_rows(list(add_sale_ids))
    for c in extra:
        c["added_by_user"] = True
    land.score(subject, s, cands + extra, t)
    chosen = land.choose(cands)
    have = {c["sale_id"] for c in chosen}
    extra = [c for c in extra if c["sale_id"] not in have]
    oldest = max((c["factors"]["years_before"] for c in chosen), default=0.0)
    recent = sum(c["factors"]["years_before"] <= 3 for c in cands)
    return chosen + extra, {"model": land.model()["version"], "candidates": len(cands), "window_years": math.ceil(oldest) or 1, "window_widened": recent < 8}


def comps_view(chosen: list[dict]) -> dict:
    """Land $/BSF: the (geometric) average of the adjusted comps, and how far they spread around it (log sd)."""
    if not chosen:
        return {"base": 0.0, "spread": None, "differs": 0.6}
    weights = [1 / len(chosen)] * len(chosen) if land.model().get("equal") else softmax_weights([c["score"] for c in chosen], 1.0)      # the picked sales count the same
    logs = [math.log(max(float(c["price_per_bsf"]), 1)) + c["adjust"] for c in chosen]
    for c, w, l in zip(chosen, weights, logs):
        c["comp_ppbsf"], c["normalized_ppbsf"] = float(c["price_per_bsf"]), math.exp(l)
        c["weight"], c["reason"] = w, land.reason(c) + (" (added by you)" if c.get("added_by_user") else "")
    mu = sum(w * l for w, l in zip(weights, logs))
    return {"base": math.exp(mu), "spread": math.sqrt(sum(w * (l - mu) ** 2 for w, l in zip(weights, logs))), "differs": sum(w * c["differs"] for w, c in zip(weights, chosen))}


def fee_ppbsf(subject: dict, as_of: str | None = None, exclude_sale_ids=(), add_sale_ids=(), exclude_bbl=None) -> dict:
    """Land $/BSF for a lot on a date: what the fee value, calibration and both other structures build on."""
    t = date.fromisoformat(as_of) if as_of else date.today()
    s = land.site(subject, t)
    chosen, meta = pick_comps(subject, as_of, exclude_sale_ids, add_sale_ids, exclude_bbl=exclude_bbl, site=s)
    if len(chosen) < land.model()["least"]:                          # a special site: too few close sales to put a price on it
        chosen, meta["special"] = [], True
    v = comps_view(chosen)
    return {"chosen": chosen, "meta": meta, "base": v["base"], "fee_ppbsf": v["base"], "spread": v["spread"], "house": s["cls"] == "house",
            "half_width": land.half_width(v["spread"] if v["spread"] is not None else 0.6, v["differs"], land.disagreement(chosen))}


# ---------------------------------------------------------------- structure comps
def structure_comps_near(subject: dict, structure: str, as_of: str | None = None, exclude_ids=(),
                         include_synthetic: bool = False, exclude_bbls=()) -> list[dict]:
    """Real, verified, priced same-structure comps within 1 mile and the 2 years before `as_of`, best first (max 3).
    `include_synthetic` is for training and testing only."""
    cfg = params.setting("structure_rules")
    d = date.fromisoformat(as_of) if as_of else date.today()
    start = d - timedelta(days=int(365.25 * float(cfg["window_years"])))
    rows = db.all("""SELECT * FROM structure_comps WHERE structure = %s AND lat IS NOT NULL AND deal_date >= %s AND deal_date < %s
                       AND implied_multiple IS NOT NULL AND fit_weight > 0 AND (%s OR (NOT is_synthetic AND verified))
                       AND NOT (id = ANY(%s)) AND NOT (coalesce(bbl, '') = ANY(%s))""",
                  (structure, start, d, include_synthetic, list(exclude_ids) or [0], list(exclude_bbls) or [""]))
    near = []
    for r in rows:
        r["distance_km"] = round(haversine_m(subject["lat"], subject["lon"], r["lat"], r["lon"]) / 1000, 3)
        if r["distance_km"] <= float(cfg["max_km"]):
            r["years_before"] = (d - r["deal_date"]).days / 365.25
            near.append(r)
    ranker = get_structure_ranker()
    for r, s in zip(near, ranker.score(subject, near)):
        r["score"] = s
    near.sort(key=lambda r: r["score"], reverse=True)
    return near[: int(cfg["k"])]


def structure_per_unit(structure: str, fee_ppbsf_value: float, multiple: float, near: list[dict]) -> dict:
    """Comp-anchored price per unit: blend the nearby deals' own $/SF (fit-weighted) with the anchor
    fee $/BSF x multiple, which counts as anchor_k comps."""
    cfg = params.setting("structure_rules")
    k = float(cfg["anchor_k"][structure])
    anchor = fee_ppbsf_value * multiple
    pts = []
    for r in near:
        metric = float(r["comp_metric_value"]) / float(r["comp_metric_sf"])
        r["metric_per_sf"] = round(metric, 2)
        pts.append((float(r["fit_weight"]), math.log(metric)))
    tw = sum(w for w, _ in pts)
    if anchor <= 0:
        return {"anchor": 0.0, "per_unit": 0.0, "comp_share": 0.0, "comps_geo": None}
    per = math.exp((sum(w * l for w, l in pts) + k * math.log(anchor)) / (tw + k))
    if pts:                                       # the multiple in the anchor is already limited; the blend with deals gets the same limit
        per = fee_ppbsf_value * params.limit_share(per / fee_ppbsf_value, structure)
    for r in near:
        r["weight_share"] = round(float(r["fit_weight"]) / (tw + k), 3)
    geo = math.exp(sum(w * l for w, l in pts) / tw) if tw else None
    return {"anchor": anchor, "per_unit": per, "comp_share": tw / (tw + k), "comps_geo": geo}


def rights_sf(subject: dict, requested: float | None) -> tuple[float, str]:
    """Air rights SF to value: what the seller wants to sell, else every unused buildable SF on the lot."""
    unused = max(float(subject.get("bsf") or 0) - float(subject.get("bldgarea") or 0), 0.0)
    if requested and requested > 0:
        return float(requested), "seller"
    return unused, "unused"


def first_year_rent(total: float) -> float:
    """What rent could start at if its whole stream is worth `total` today (settings.lease_rent: length, yearly increase, discount rate). An illustration only."""
    c = params.setting("lease_rent")
    n, g, r = float(c["years"]), float(c["growth"]), float(c["rate"])
    return total / n * (1 + r) if abs(r - g) < 1e-9 else total * (r - g) / (1 - ((1 + g) / (1 + r)) ** n)


# ---------------------------------------------------------------- valuation
def _band(fee_half: float, struct: str, n_near: int) -> float:
    """Half-width of the range in log terms. Fee: land.half_width, set to hold about 2 in 3 sales. Structures: the backtest error
    of the rule, a little tighter when nearby deals exist."""
    if struct == "fee":
        return fee_half
    b = float(params.setting("structure_rules")["band_log"][struct])
    if struct == "ground_lease":                  # nearby lease deals did not make the estimate better in the backtest
        return b
    return b * (0.85 if n_near else 1.15)


def value_devsite(subject: dict, structures: list[str], as_of: str | None = None, exclude_sale_ids=(), add_sale_ids=(),
                  exclude_structure_ids=(), air_rights_sf: float | None = None) -> list[dict]:
    f = fee_ppbsf(subject, as_of, exclude_sale_ids, add_sale_ids, exclude_bbl=subject.get("bbl"))
    chosen, meta = f["chosen"], f["meta"]
    bsf = float(subject.get("bsf") or 0)
    warnings = []
    if not subject.get("far_resolved"):
        warnings.append("Max FAR could not be resolved from the zoning tables for this district, so buildable SF may be 0 or understated.")
    if subject.get("wide_narrow_differs"):
        warnings.append("This district allows more FAR on a wide street. The narrow-street FAR was used, which is conservative.")
    if meta["window_widened"]:
        warnings.append(f"Fewer than 8 development site sales within 1.5 miles in the 3 years before this date, so comps go back up to {meta['window_years']:g} years.")
    if len(chosen) < 4:
        warnings.append("Fewer than 4 usable sales within 1.5 miles. This lot needs a professional opinion, so we do not put a price on it.")
    if f["house"]:
        warnings.append("This lot has a 1 or 2 family home. The model is built for commercial sites, so treat this value as rough.")
    med_km = sorted(c["distance_km"] for c in chosen)[len(chosen) // 2] if chosen else 99
    out = []
    for s in [x for x in (structures or ["fee"]) if x in STRUCTURES]:
        if s in STRUCTURE_ONLY and not covers_structures(subject):
            out.append({"structure": s, "unavailable": True,
                        "message": f"{LABEL[s]} valuations cover Manhattan and Brooklyn lots for now. The fee value is shown instead."})
            continue
        w = list(warnings)
        steps = [
            {"key": "fee_ppbsf", "label": f"Land value: {len(chosen)} comparable sales from the last {meta['window_years']:g} years",
             "value": round(f["fee_ppbsf"], 2), "unit": "$/BSF",
             "note": "Average of the comps' adjusted $/BSF, each counted equally. Each sale is "
                     "adjusted part of the way for how your site differs from it."},
        ]
        mult, msrc, sway, near, qty, qty_label, qty_src, unit = 1.0, {"kind": "fee"}, 0.0, [], bsf, "Buildable SF", "zoning", "total"
        per_unit = f["fee_ppbsf"]
        if s != "fee":
            mult, msrc = params.structure_multiple(subject.get("nta_code"), s, subject)
            near = structure_comps_near(subject, s, as_of, exclude_ids=exclude_structure_ids, exclude_bbls=[subject.get("bbl")])
            su = structure_per_unit(s, f["fee_ppbsf"], mult, near)
            per_unit, sway = su["per_unit"], (su["per_unit"] / su["anchor"] - 1) if su["anchor"] else 0.0
            dflt = "50% of land $/BSF" if s == "air_rights" else "60% of land value"
            src_note = {"nta": f"Converts land value to this structure. Default {dflt}, shifted by the real deals in and near this "
                               f"NTA ({msrc['n_comps']} here) and this lot's size, density and transit (regularized BYM2 model).",
                        "level": f"Default {dflt}, shifted by the Manhattan and Brooklyn deals (none in or near this NTA).",
                        "prior": f"Default {dflt} (calibration pending)."}[msrc["kind"]]
            unit_word = "$/rights SF" if s == "air_rights" else "$/BSF"
            steps.append({"key": "multiple", "value": round(mult, 4), "unit": "x", "note": src_note,
                          "label": "Air rights multiple (air rights price per SF as a share of land $/BSF)" if s == "air_rights"
                                   else "Ground lease multiple (total value of the lease as a share of land value)"})
            steps.append({"key": "anchor", "label": "Model estimate (land $/BSF x multiple)", "value": round(su["anchor"], 2),
                          "unit": unit_word})
            if near:
                steps.append({"key": "comps_geo", "label": f"Nearby {LABEL[s].lower()} deals ({len(near)} within 1 mile, 2 years)",
                              "value": round(su["comps_geo"], 2), "unit": unit_word,
                              "note": "Weighted by how well each deal is documented."})
                steps.append({"key": "blend", "label": "Blended price", "value": round(per_unit, 2), "unit": unit_word,
                              "note": f"Nearby deals carry {round(su['comp_share'] * 100)}% of the weight, the model estimate the rest."})
            else:
                steps.append({"key": "blend", "label": "Price used", "value": round(per_unit, 2), "unit": unit_word,
                              "note": "No real deals within 1 mile and 2 years, so the model estimate is used as is."})
            if s == "air_rights":
                qty, qty_src = rights_sf(subject, air_rights_sf)
                qty_label = "Air rights SF being sold"
                if qty_src == "unused":
                    w.append("No transfer size was given, so all unused buildable SF on the lot was valued.")
                if qty <= 0:
                    w.append("The lot shows no unused buildable SF, so there are no air rights to value. Tell us the SF if that is wrong.")
            if not near:
                w.append(f"No real {LABEL[s].lower()} deals within 1 mile in the last 2 years, so this leans on the calibrated multiple.")
        value = per_unit * qty
        steps.append({"key": "qty", "label": qty_label, "value": round(qty), "unit": "SF",
                      "note": {"zoning": "Lot area x max FAR from the zoning tables.", "seller": "As you told us.",
                               "unused": "Buildable SF minus the floor area already built."}[qty_src]})
        steps.append({"key": "result", "label": "Total value of the lease" if s == "ground_lease" else "Value", "value": round(value), "unit": "$"})
        band = _band(f["half_width"], s, len(near))
        out.append({
            "structure": s, "label": LABEL[s], "unit": unit, "base_ppbsf": round(f["fee_ppbsf"], 2), "nta_multiple": 1.0,
            "structure_factor": round(mult, 4), "sway": round(sway, 4), "value": round(value),
            "value_low": round(value * math.exp(-band)), "value_high": round(min(value * math.exp(band), *([f["fee_ppbsf"] * bsf * math.exp(f["half_width"])] if s == "ground_lease" else []), math.inf)),
            "comps": chosen,
            "versions": {"engine": "devsite-v3", **meta},
            "explanation": {
                "formula": {"fee": "average of the adjusted comps' $/BSF x buildable SF",
                            "air_rights": "land $/BSF x air rights multiple x (1 + sway) x rights SF",
                            "ground_lease": "land $/BSF x ground lease multiple x (1 + sway) x buildable SF"}[s],
                "steps": steps, "fee_ppbsf": round(f["fee_ppbsf"], 2), "bsf": bsf, "quantity_sf": round(qty),
                "quantity_source": qty_src, "multiple_source": msrc, "spread_log": round(f["spread"] or 0, 3), "band_log": round(band, 3),
                "median_comp_km": med_km, "warnings": w, "window_years": meta["window_years"],
                "structure_comps": [{k: r.get(k) for k in ("id", "address", "bbl", "nta_code", "deal_date", "price", "sf", "price_per_sf",
                                                           "comp_metric_value", "comp_metric_sf", "implied_multiple", "metric_per_sf", "weight_share", "fit_weight",
                                                           "distance_km", "lat", "lon")}
                                    | {"deal_date": str(r["deal_date"])} for r in near],
                "structure_comps_used": len(near),
                **({"lease_rent": {**params.setting("lease_rent"), "first_year": round(first_year_rent(value))}} if s == "ground_lease" else {})},
        })
    return out
