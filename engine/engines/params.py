"""Pricing parameters set by the team in the admin console (NTA multiples, structure factors, settings)."""
from .. import db

DEFAULTS = {
    # MVP v1 picker rules: always 5 fee comps sold within the 2 years before the valuation date. If a date has fewer than
    # 5 anywhere in the city (early 2016), the window widens step by step and the valuation says so.
    "comp_rules": {"fee_k": 5, "window_years": 2, "fallback_years": [3, 5], "min_candidates": 25},
    # Up to 3 real same-structure comps within 1 mile, also within the 2 years before the date. Each pulls the structure
    # multiple toward its own implied multiple by weight_per_comp x fit_weight, capped in total.
    # Structure value per unit = fit-weighted geometric blend of those comps' own $/SF with an anchor (fee $/BSF x NTA
    # structure multiple) that counts as anchor_k comps. anchor_k, prior_n and band_log were tuned by leave-one-out
    # backtests on the real Manhattan comps (models/structure_anchor_study.py, 2026-11-19): air rights lean on nearby
    # deals, ground leases lean on the calibrated multiple because lease values vary a lot between lots.
    "structure_rules": {"k": 3, "max_km": 1.609, "window_years": 2,
                        "anchor_k": {"air_rights": 1.0, "ground_lease": 12.0},
                        # smooth limit on a structure's price as a share of land value (2026-12-14, models/structure_regularization.py):
                        # ordinary shares barely move, none passes default x limit . Hard caps on the multiple and on its blend
                        # with nearby deals: air rights 75% of land $/BSF (user rule, 2026-12-14), a ground lease 100%, since the owner also gets the
                        # land back at the end, so leasing cannot be worth more than selling
                        "soft_limit": {"air_rights": 1.75, "ground_lease": 2.5}, "hard_cap": {"air_rights": 0.75, "ground_lease": 1.0},
                        "prior_n": {"air_rights": 3.0, "ground_lease": 12.0}, "neighbor_w": 0.5,
                        "band_log": {"air_rights": 0.46, "ground_lease": 0.70}},
    # first year rent shown next to a ground lease total: an illustration, never part of the value. 99 years, rent up 2% a year, discounted at 110% of the
    # federal long term rate (4.7% in 2026), the way the recorded lease amounts are figured
    "lease_rent": {"years": 99, "growth": 0.02, "rate": 0.0517},
    "fundamental": {"range_pct": 0.10},
}
# Broker priors the structure multiples shrink toward: air rights price / fee land value per BSF. Ground lease: total
# value of the lease (present value of all rent) / fee land value. There is no market rule for it, so it starts near the middle of the real deals. Fee is 1.0 by definition.
PRIORS = {"fee": 1.0, "air_rights": 0.50, "ground_lease": 0.60}


def setting(key: str) -> dict:
    return {**DEFAULTS.get(key, {}), **(db.setting(key) or {})}


def nta_multiples() -> dict[str, float]:
    return {r["nta_code"]: float(r["multiple"]) for r in db.all("SELECT nta_code, multiple FROM nta_multiples")}


def nta_multiple(nta_code: str | None) -> tuple[float, bool]:
    """(multiple, is_placeholder). Unknown NTA -> 1.0 placeholder."""
    row = db.one("SELECT multiple, is_placeholder FROM nta_multiples WHERE nta_code = %s", (nta_code,))
    return (float(row["multiple"]), bool(row["is_placeholder"])) if row else (1.0, True)


def structure_factor(structure: str) -> tuple[float, bool]:
    row = db.one("SELECT factor, is_placeholder FROM structure_factors WHERE structure = %s", (structure,))
    return (float(row["factor"]), bool(row["is_placeholder"])) if row else (1.0, True)


# BYM2 priors, nearby-deal weights and limit_share (a smooth limit, plus a hard 75% cap on air rights) keep results sane.
# Air rights 20-75% and ground lease 2-10% are also the benchmarks that calibrate_v2.multiple_ranges reports.
_SLOT: dict = {}


def reset_structure_cache():
    _SLOT.clear()


def limit_share(share: float, structure: str) -> float:
    """default x exp(B tanh(log(share / default) / B)), B = log(soft_limit), then the hard cap if the structure has one: keeps one odd deal or an unusual lot from producing
    air rights or a lease worth more than the land itself."""
    import math
    cfg = setting("structure_rules")
    lim, cap = float(cfg["soft_limit"].get(structure) or 0), float(cfg["hard_cap"].get(structure) or math.inf)
    if share <= 0:
        return share
    if lim > 1:
        b = math.log(lim)
        share = PRIORS[structure] * math.exp(b * math.tanh(math.log(share / PRIORS[structure]) / b))
    return min(share, cap)


def structure_lot_model(structure: str) -> dict | None:
    if structure not in _SLOT:
        row = db.one("SELECT metrics FROM model_registry WHERE name = %s AND active", (f"structure_lot_{structure}",))
        _SLOT[structure] = (row or {}).get("metrics") or None
    return _SLOT[structure]


def apply_structure_lot(mult: float, x: list, lm: dict | None, structure: str) -> float:
    """Area multiple x the lot part exp(x . beta) of the structure model (BYM2 + lot features), then limit_share.
    Lot features count at most 2.5 sd from the typical deal's, so the model is never stretched past the lots it was fitted on."""
    import math
    from .lotmult import standardize
    if lm and lm.get("beta") and x is not None:
        mult *= math.exp(sum(b * v for b, v in zip(lm["beta"], (max(-2.5, min(2.5, z)) for z in standardize(x, lm)))))
    return limit_share(mult, structure)


def structure_multiple(nta_code: str | None, structure: str, subject: dict | None = None) -> tuple[float, dict]:
    """The structure multiple: land $/BSF -> air rights price per SF, or land value -> total value of a ground lease. The broker
    default (air rights 0.50, ground lease 0.60) shifted by the real deals: the NTA part from nta_structure_multiples and,
    when the subject lot is given, the lot part (BYM2 + lot features), with the smooth limit of limit_share.
    Falls back to the fitted level, then the default."""
    from .lotmult import raw_x
    row = db.one("SELECT multiple, n_comps, eff_weight, spread, prior FROM nta_structure_multiples WHERE nta_code = %s AND structure = %s",
                 (nta_code, structure))
    lm = structure_lot_model(structure)
    x = raw_x(subject) if subject else None
    if row:
        m = float(row["multiple"])
        return apply_structure_lot(m, x, lm, structure), {
            "kind": "nta", "n_comps": row["n_comps"], "eff_weight": float(row["eff_weight"] or 0),
            "spread": float(row["spread"]) if row["spread"] is not None else None, "area_multiple": m}
    sf, placeholder = structure_factor(structure)
    if not placeholder:
        return apply_structure_lot(sf, x, lm, structure), {"kind": "level", "n_comps": 0, "eff_weight": 0.0, "spread": None}
    return PRIORS[structure], {"kind": "prior", "n_comps": 0, "eff_weight": 0.0, "spread": None}
