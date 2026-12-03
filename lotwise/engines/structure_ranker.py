"""Structure comp picker slot: orders same-structure comps (ground lease / air rights) within 1 mile.

Baseline: nearer, more recent, better-documented (fit_weight) deals on similar lots first. Trained: a small CatBoost ranker
from models/train_structure_ranker.py, exported as pure Python to model_store/structure_ranker.py and switched on in
model_registry (name 'structure_ranker', kind 'trained')."""
import importlib
import math

from .. import db
from .comps import zoning_family

FEATURES = ["dist_km", "years_before", "log_bsf_ratio", "far_diff", "same_nta", "same_family", "fit_weight", "subway_diff_km"]


def features(subject: dict, r: dict) -> dict:
    s_bsf = max(float(subject.get("bsf") or 1), 1)
    c_bsf = max(float(r.get("lot_bsf") or 1), 1)
    return {
        "dist_km": float(r["distance_km"]),
        "years_before": float(r.get("years_before") or 0),
        "log_bsf_ratio": abs(math.log(c_bsf / s_bsf)),
        "far_diff": abs(float(r.get("max_far") or 0) - float(subject.get("max_far") or 0)),
        "same_nta": 1.0 if r.get("nta_code") and r.get("nta_code") == subject.get("nta_code") else 0.0,
        "same_family": 1.0 if zoning_family(r.get("zonedist1")) == zoning_family(subject.get("zonedist1")) else 0.0,
        "fit_weight": float(r.get("fit_weight") or 0),
        "subway_diff_km": abs(float(r.get("subway_dist_m") or 0) - float(subject.get("subway_dist_m") or 0)) / 1000,
    }


BASELINE = {"dist_km": -1.2, "years_before": -0.35, "log_bsf_ratio": -0.3, "far_diff": -0.1, "same_nta": 0.3, "same_family": 0.2,
            "fit_weight": 0.8, "subway_diff_km": -0.2}


class Baseline:
    name, version, kind = "structure_ranker", "baseline-structure-v1", "baseline"

    def score(self, subject: dict, rows: list[dict]) -> list[float]:
        return [sum(w * features(subject, r)[k] for k, w in BASELINE.items()) for r in rows]


class Trained:
    kind = "trained"

    def __init__(self, module, version: str):
        self.module, self.version, self.name = module, version, "structure_ranker"

    def score(self, subject: dict, rows: list[dict]) -> list[float]:
        return [float(self.module.apply_catboost_model([features(subject, r)[k] for k in FEATURES])) for r in rows]


_cache: dict = {}


def get_structure_ranker():
    row = db.one("SELECT version, kind, active FROM model_registry WHERE name = 'structure_ranker'")
    if row and row["active"] and row["kind"] == "trained":
        if row["version"] not in _cache:
            try:
                mod = importlib.reload(importlib.import_module("lotwise.model_store.structure_ranker"))
                _cache.clear()
                _cache[row["version"]] = Trained(mod, row["version"])
            except Exception:
                return Baseline()
        return _cache[row["version"]]
    return Baseline()
