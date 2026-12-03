"""The lot part of the fee multiple (2026-12-03).

The fee multiple of a lot = its area (NTA) multiple x exp(x_lot . beta). Both come from one BYM2 model fitted on past
development-site sales (lotwise.bym2, run by calibrate_v2.fee_multiples_from): the area part sits in nta_multiples, the
lot part (feature means, sds and beta) in model_registry under 'fee_lot_multiple'. Comps are normalized by their own lot
multiple and the base is scaled by the subject's, so the lot features act as a size / zoning / transit adjustment.
With no fitted model the lot factor is 1.0 (area multiple only)."""
import math
import time

from .. import db

FEATURES = ["log_bsf", "max_far", "log_front", "log_subway", "fam_commercial", "fam_manufacturing", "fam_mixed", "mih", "log_ped"]
_CACHE = {"t": 0.0, "m": None}


def _f(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def raw_x(d: dict) -> list:
    """Lot features from a sale row, a comp row or a subject (missing -> None, filled with the mean)."""
    from .comps import zoning_family
    bsf, far, front, sub = _f(d.get("bsf")), _f(d.get("max_far")), _f(d.get("lotfront")), _f(d.get("subway_dist_m"))
    ped = d.get("ped_count")
    if ped is None and isinstance(d.get("ped"), dict):
        ped = d["ped"].get("count")
    ped = _f(ped)
    fam = d.get("zoning_family") or zoning_family(d.get("zonedist1"))
    return [math.log(bsf) if bsf and bsf > 0 else None, far if far and far > 0 else None,
            math.log(front) if front and front > 0 else None, math.log(sub + 50) if sub is not None and sub >= 0 else None,
            1.0 if fam == "Commercial" else 0.0, 1.0 if fam == "Manufacturing" else 0.0,
            1.0 if str(fam).startswith("Mixed") else 0.0, 1.0 if str(d.get("mih") or "").upper().startswith("Y") else 0.0,
            math.log(ped + 100) if ped is not None and ped >= 0 else None]


def standardize(x: list, m: dict) -> list[float]:
    return [0.0 if v is None else (v - mu) / sd for v, mu, sd in zip(x, m["mean"], m["sd"])]


def model(max_age: float = 60.0) -> dict | None:
    if time.time() - _CACHE["t"] > max_age:
        row = db.one("SELECT metrics FROM model_registry WHERE name = 'fee_lot_multiple' AND active")
        _CACHE.update({"t": time.time(), "m": (row or {}).get("metrics") or None})
    return _CACHE["m"]


def reset():
    _CACHE["t"] = 0.0


def factor(d: dict, m: dict | None = None) -> float:
    m = m if m is not None else model()
    if not m or not m.get("beta"):
        return 1.0
    z = standardize(raw_x(d), m)
    return math.exp(sum(b * v for b, v in zip(m["beta"], z)))
