"""The comp picker slot.

Baseline: a hand-weighted similarity score. Corrected (2026-12-03): that score plus a CatBoost correction trained on top
of it (kind='corrected'). Trained: a CatBoost ranker on its own, trained by
models/train_comp_ranker.py and exported as pure Python (CatBoost `format="python"`), so the e2-micro needs no
CatBoost install. Drop the exported file at api/lotwise/model_store/comp_ranker.py, activate it in model_registry
(kind='trained'), restart the API — valuations switch over with no other code change."""
import importlib
import math

from .. import db
from .comps import FEATURES

BASELINE_WEIGHTS = {"dist_km": -0.55, "log_bsf_ratio": -0.8, "far_diff": -0.35, "same_family": 0.6, "same_nta": 0.5,
                    "years_before": -0.12, "log_ped_ratio": -0.3, "subway_diff_km": -0.4}


class BaselineRanker:
    name, version, kind = "comp_ranker", "baseline-similarity-v1", "baseline"

    def score(self, cands: list[dict]) -> list[float]:
        return [baseline_score(c["features"]) for c in cands]


class RandomRanker:
    """Evaluation baseline: random scores (seeded, so a run is repeatable). Never used for a seller's valuation."""
    name, version, kind = "comp_ranker", "random", "random"

    def __init__(self, seed: int = 0):
        import random
        self.rng = random.Random(seed)

    def score(self, cands: list[dict]) -> list[float]:
        return [self.rng.random() for _ in cands]


def baseline_score(features: dict) -> float:
    return sum(w * features[k] for k, w in BASELINE_WEIGHTS.items())


class CorrectedRanker:
    """Hand-weighted similarity score + a CatBoost correction learned on top of it (trained with the hand score as the
    fixed starting point, so with nothing to learn the correction stays near 0 and this is the hand rule)."""
    kind = "corrected"

    def __init__(self, module, version: str):
        self.module, self.version, self.name = module, version, "comp_ranker"

    def score(self, cands: list[dict]) -> list[float]:
        return [baseline_score(c["features"]) + float(self.module.apply_catboost_model([c["features"][k] for k in FEATURES]))
                for c in cands]


class TrainedRanker:
    kind = "trained"

    def __init__(self, module, version: str):
        self.module, self.version, self.name = module, version, "comp_ranker"

    def score(self, cands: list[dict]) -> list[float]:
        # CatBoost python export exposes apply_catboost_model(float_features) for a single row.
        return [float(self.module.apply_catboost_model([c["features"][k] for k in FEATURES])) for c in cands]


_cache: dict = {}


def get_ranker():
    row = db.one("SELECT version, kind, active FROM model_registry WHERE name = 'comp_ranker'")
    if row and row["active"] and row["kind"] in ("trained", "corrected"):
        key = row["version"]
        if key not in _cache:
            try:
                mod = importlib.import_module("lotwise.model_store.comp_ranker")
                importlib.reload(mod)
                _cache.clear()
                _cache[key] = (CorrectedRanker if row["kind"] == "corrected" else TrainedRanker)(mod, key)
            except Exception:                                   # model file missing or broken -> stay on baseline
                return BaselineRanker()
        return _cache[key]
    return BaselineRanker()


def softmax_weights(scores: list[float], temp: float = 0.6) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    ex = [math.exp((s - m) / temp) for s in scores]
    t = sum(ex)
    return [e / t for e in ex]
