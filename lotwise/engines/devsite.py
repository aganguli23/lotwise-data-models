"""Development-site engine (MVP v1).

  fee $/BSF       = comps base $/BSF x fee NTA multiple
  fee value       = fee $/BSF x lot BSF
  air rights      = blended $/rights SF x rights SF being sold
  ground lease    = blended rent $/BSF x lot BSF                                         -> year-1 ground rent ($/yr)
  blended $/SF    = fit-weighted geometric blend of up to 3 real same-structure deals within 1 mile and 2 years with the
                    anchor "fee $/BSF x NTA structure multiple", which counts as anchor_k deals (settings.structure_rules)

- Comps base: always 5 fee development-site sales from the 2 years before the valuation date, chosen by the comp picker
  (ranker.py). Each comp's $/BSF is divided by its own NTA's multiple first, so a pricier neighborhood does not leak into
  the subject. The subject's multiple is applied once.
- Structure multiples come from calibration on real Manhattan and Brooklyn comps (nta_structure_multiples), shrunk toward the broker
  priors (air rights 0.50, ground lease 0.04) and toward adjacent NTAs. Ground lease and air rights cover Manhattan and Brooklyn.
- Synthetic comps never enter a seller's valuation. The blend weights were tuned by leave-one-out backtests.
"""
import math
from datetime import date, timedelta

from .. import db
from ..property_lookup import haversine_m
from . import comps as C
from . import lotmult, params
from .ranker import get_ranker, softmax_weights
from .structure_ranker import get_structure_ranker

STRUCTURES = ("fee", "ground_lease", "air_rights")
LABEL = {"fee": "Fee sale", "air_rights": "Air rights sale", "ground_lease": "Ground lease"}
STRUCTURE_ONLY = ("ground_lease", "air_rights")
STRUCTURE_BOROUGHS = ("1", "3")   # Manhattan and Brooklyn have real ground lease / air rights deals


def covers_structures(subject: dict) -> bool:
    return str(subject.get("bbl") or "")[:1] in STRUCTURE_BOROUGHS


def _sale_rows(sale_ids: list[str], subject: dict, as_of) -> list[dict]:
    if not sale_ids:
        return []
    rows = db.all("""SELECT s.*, f.ped_count FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
                     WHERE s.sale_id = ANY(%s) AND s.lat IS NOT NULL AND s.price_per_bsf > 0""", (list(sale_ids),))
    d = date.fromisoformat(as_of) if as_of else date.today()
    C.enrich(subject, rows, d.isoformat())
    for r in rows:
        r["features"] = C.features(subject, r, d)
        r["distance_km"] = round(r["features"]["dist_km"], 2)
    return rows


def pick_comps(subject: dict, as_of: str | None = None, exclude_sale_ids=(), add_sale_ids=(),
               exclude_bbl: str | None = None) -> tuple[list[dict], dict]:
    """The 5 best fee comps from the 2 years before `as_of` (widening only if the whole city has fewer than 5)."""
    cfg = params.setting("comp_rules")
    k = int(cfg["fee_k"])
    excl = set(exclude_sale_ids)
    window = float(cfg["window_years"])
    cands, widen = [], 0
    # widen the frontage band first (2 steps), then the time window, only as far as needed to reach 5 comps
    plan = [(float(cfg["window_years"]), w, False) for w in (0, 1, 2)] + [(float(y), 2, False) for y in cfg["fallback_years"]]
    plan.append((float(cfg["fallback_years"][-1]), 2, True))   # last resort: wider box, still the subject's borough
    ranker = get_ranker()
    # simple picker: k-means market-segment gate, widened to the next-closest segments only until 5 comps qualify
    gates = [None]
    seg = None
    if ranker.kind == "simple":
        from ..lot_profile import cluster_for
        seg = cluster_for(subject, ranker.model)
        if seg is not None:
            order = ranker.model["cluster_order"][seg]
            gates = [order[:m] for m in range(1, len(order) + 1)]
    for gate in gates:
        for yrs, wf, wide in plan:
            cands = [c for c in C.candidates(subject, as_of, int(cfg["min_candidates"]), exclude_bbl, years=yrs, frontage_widen=wf, wide=wide,
                                             clusters=gate) if c["sale_id"] not in excl]
            window, widen = yrs, wf
            if len(cands) >= k:
                break
        if len(cands) >= k:
            break
    for c, s in zip(cands, ranker.score(cands)):
        c["score"] = s
    cands.sort(key=lambda c: c["score"], reverse=True)
    chosen = cands[:k]
    have = {c["sale_id"] for c in chosen}
    extra = _sale_rows([s for s in add_sale_ids if s not in have], subject, as_of)
    if extra:
        for c, s in zip(extra, ranker.score(extra)):
            c["score"], c["added_by_user"] = s, True
        chosen += extra
    return chosen, {"ranker": ranker.version, "ranker_kind": ranker.kind, "candidates": len(cands), "segment": seg,
                    "segments_used": len(gate) if gates != [None] and gate else None,
                    "window_years": window, "window_widened": window > float(cfg["window_years"]), "frontage_widened": widen,
                    "frontage_band_ft": [round(x) if x < 1e8 else None for x in C.frontage_band(subject, widen)]}


def base_ppbsf(chosen: list[dict]) -> dict:
    """Score-weighted geometric mean of NTA-normalized comp $/BSF, plus its spread (log sd)."""
    if not chosen:
        return {"base": 0.0, "spread": None}
    weights = softmax_weights([c["score"] for c in chosen])
    logs = []
    for c, w in zip(chosen, weights):
        m = 1.0                                   # no multiple on land $/BSF: comps count at their own $/BSF
        c["comp_ppbsf"] = float(c["price_per_bsf"])
        c["comp_nta_multiple"] = m
        c["normalized_ppbsf"] = c["comp_ppbsf"] / m
        c["weight"] = w
        c["reason"] = C.reason(c) + (" (added by you)" if c.get("added_by_user") else "")
        logs.append(math.log(max(c["normalized_ppbsf"], 1)))
    mu = sum(w * l for w, l in zip(weights, logs))
    var = sum(w * (l - mu) ** 2 for w, l in zip(weights, logs))
    return {"base": math.exp(mu), "spread": math.sqrt(var)}


def fee_ppbsf(subject: dict, as_of: str | None = None, exclude_sale_ids=(), add_sale_ids=(), exclude_bbl=None) -> dict:
    """The engine's fee $/BSF for a lot on a date: what calibration and every structure build on."""
    chosen, meta = pick_comps(subject, as_of, exclude_sale_ids, add_sale_ids, exclude_bbl=exclude_bbl)
    b = base_ppbsf(chosen)
    # Land $/BSF is the comps' weighted average itself: no multiple is applied to it (2026-12-03, user rule). The only
    # multiples are the air rights and ground lease conversion factors, applied after (params.structure_multiple).
    return {"chosen": chosen, "meta": meta, "base": b["base"], "spread": b["spread"], "nta_multiple": 1.0,
            "nta_placeholder": False, "fee_ppbsf": b["base"]}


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


# ---------------------------------------------------------------- valuation
def _band(fee_spread: float | None, struct: str, n_near: int) -> float:
    """Half-width of the range in log terms. Fee: the comps' own spread. Structures: the backtest error of the rule,
    a little tighter when nearby deals exist."""
    if struct == "fee":
        s = fee_spread if fee_spread is not None else 0.35
        return min(max(s, 0.10), 0.50)
    b = float(params.setting("structure_rules")["band_log"][struct])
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
    if meta["frontage_widened"]:
        warnings.append("Too few comps with similar frontage, so the frontage match was loosened"
                        + (" to any lot over 25 ft." if meta["frontage_widened"] >= 2 else " to 1/3x-3x."))
    if meta["window_widened"]:
        warnings.append(f"Fewer than 5 development-site sales in the 2 years before this date, so comps go back {meta['window_years']:g} years.")
    if len(chosen) < 5:
        warnings.append("Fewer than 5 comparable sales were available. Treat this value as rough.")
    med_km = sorted(c["distance_km"] for c in chosen)[len(chosen) // 2] if chosen else 99
    fee_spread = f["spread"] if f["spread"] is not None else 0.35
    out = []
    for s in [x for x in (structures or ["fee"]) if x in STRUCTURES]:
        if s in STRUCTURE_ONLY and not covers_structures(subject):
            out.append({"structure": s, "unavailable": True,
                        "message": f"{LABEL[s]} valuations cover Manhattan and Brooklyn lots for now. The fee value is shown instead."})
            continue
        w = list(warnings)
        steps = [
            {"key": "comps", "label": f"Comps base: {len(chosen)} fee sales from the last {meta['window_years']:g} years",
             "value": round(f["base"], 2), "unit": "$/BSF",
             "note": "Weighted average of the comps' $/BSF, weighted by how similar each comp is to this lot."},
            {"key": "fee_ppbsf", "label": "Land value", "value": round(f["fee_ppbsf"], 2), "unit": "$/BSF"},
        ]
        mult, msrc, sway, near, qty, qty_label, qty_src, unit = 1.0, {"kind": "fee"}, 0.0, [], bsf, "Buildable SF", "zoning", "total"
        per_unit = f["fee_ppbsf"]
        if s != "fee":
            mult, msrc = params.structure_multiple(subject.get("nta_code"), s, subject)
            near = structure_comps_near(subject, s, as_of, exclude_ids=exclude_structure_ids, exclude_bbls=[subject.get("bbl")])
            su = structure_per_unit(s, f["fee_ppbsf"], mult, near)
            per_unit, sway = su["per_unit"], (su["per_unit"] / su["anchor"] - 1) if su["anchor"] else 0.0
            dflt = "50% of land $/BSF" if s == "air_rights" else "4% of land value a year"
            src_note = {"nta": f"Converts land value to this structure. Default {dflt}, shifted by the real deals in and near this "
                               f"NTA ({msrc['n_comps']} here) and this lot's size, density and transit (linear regression), capped at {'20-75%' if s == 'air_rights' else '2-10%'}.",
                        "level": f"Default {dflt}, shifted by the Manhattan and Brooklyn deals (none in or near this NTA).",
                        "prior": f"Default {dflt} (calibration pending)."}[msrc["kind"]]
            unit_word = "$/rights SF" if s == "air_rights" else "$/BSF per year"
            steps.append({"key": "multiple", "value": round(mult, 4), "unit": "x", "note": src_note,
                          "label": "Air rights multiple (air rights price per SF as a share of land $/BSF)" if s == "air_rights"
                                   else "Ground lease multiple (year-1 rent as a share of land value)"})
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
            else:
                unit = "per_year"
            if not near:
                w.append(f"No real {LABEL[s].lower()} deals within 1 mile in the last 2 years, so this leans on the calibrated multiple.")
        value = per_unit * qty
        steps.append({"key": "qty", "label": qty_label, "value": round(qty), "unit": "SF",
                      "note": {"zoning": "Lot area x max FAR from the zoning tables.", "seller": "As you told us.",
                               "unused": "Buildable SF minus the floor area already built."}[qty_src]})
        steps.append({"key": "result", "label": "Year-1 ground rent" if unit == "per_year" else "Value", "value": round(value),
                      "unit": "$/yr" if unit == "per_year" else "$"})
        band = _band(fee_spread, s, len(near))
        confidence = max(0.05, min(0.95, 1 - band * 1.1 - min(med_km, 5) * 0.04 - (0.15 if len(chosen) < 5 else 0)
                                       - (0.1 if s != "fee" and msrc["kind"] != "nta" else 0)))
        out.append({
            "structure": s, "label": LABEL[s], "unit": unit, "base_ppbsf": round(f["base"], 2), "nta_multiple": f["nta_multiple"],
            "structure_factor": round(mult, 4), "sway": round(sway, 4), "value": round(value),
            "value_low": round(value * math.exp(-band)), "value_high": round(value * math.exp(band)),
            "confidence": round(confidence, 2), "comps": chosen,
            "versions": {"engine": "devsite-v2", **meta},
            "explanation": {
                "formula": {"fee": "comps $/BSF x buildable SF",
                            "air_rights": "land $/BSF x air rights multiple x (1 + sway) x rights SF",
                            "ground_lease": "land $/BSF x ground lease multiple x (1 + sway) x buildable SF"}[s],
                "steps": steps, "fee_ppbsf": round(f["fee_ppbsf"], 2), "bsf": bsf, "quantity_sf": round(qty),
                "quantity_source": qty_src, "multiple_source": msrc, "spread_log": round(fee_spread, 3), "band_log": round(band, 3),
                "median_comp_km": med_km, "warnings": w, "window_years": meta["window_years"],
                "structure_comps": [{k: r.get(k) for k in ("id", "address", "bbl", "nta_code", "deal_date", "price", "sf", "price_per_sf",
                                                           "comp_metric_value", "comp_metric_sf", "implied_multiple", "metric_per_sf", "weight_share", "fit_weight",
                                                           "distance_km", "lat", "lon")}
                                    | {"deal_date": str(r["deal_date"])} for r in near],
                "structure_comps_used": len(near)},
        })
    return out
