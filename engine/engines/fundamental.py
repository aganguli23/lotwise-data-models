"""Fundamental (income) engine: value = annual net operating income / cap rate.
Rents entered are annual NET rents per use; only the ones that apply to the use case are asked for."""
from . import params

RENT_KEYS = ("residential_rent", "commercial_rent", "industrial_rent", "parking_rent")


def _num(v) -> float:
    try:
        return float(str(v).replace(",", "").replace("$", "")) if v not in (None, "", "__skip__") else 0.0
    except ValueError:
        return 0.0


def value_fundamental(inputs: dict) -> dict:
    cfg = params.setting("fundamental")
    use = inputs.get("use_case") or "multifamily"
    parts = {k: _num(inputs.get(k)) for k in RENT_KEYS if _num(inputs.get(k))}
    noi = sum(parts.values())
    cap = _num(inputs.get("cap_rate"))     # required: the seller's own cap rate, no market default
    cap = cap / 100 if cap > 1 else cap
    value = noi / cap if cap else 0.0
    rng = float(cfg.get("range_pct", 0.10))
    extra = {}
    if _num(inputs.get("parking_sf")) and parts.get("parking_rent"):
        extra["parking_rent_per_sf"] = round(parts["parking_rent"] / _num(inputs.get("parking_sf")), 2)
    return {"noi": round(noi), "cap_rate": cap, "rents": {k: round(v) for k, v in parts.items()}, "use_case": use, **extra,
            "value": round(value), "value_low": round(value * (1 - rng)), "value_high": round(value * (1 + rng))}
