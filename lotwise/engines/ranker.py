"""The comp picker slot (final_simple).

Live: SimpleRanker (regression weights over comp-vs-site differences, models/train_simple_picker.py) when it is active in
model_registry, else the hand-weighted BaselineRanker. RandomRanker is the evaluation baseline only."""
import math

from .. import db
from .comps import FEATURES

BASELINE_WEIGHTS = {"dist_km": -0.55, "log_bsf_ratio": -0.8, "far_diff": -0.35, "same_family": 0.6, "same_nta": 0.5,
                    "years_before": -0.12, "log_ped_ratio": -0.3, "subway_diff_km": -0.4}


class BaselineRanker:
    name, version, kind = "comp_ranker", "baseline-similarity-v1", "baseline"

    def score(self, cands: list[dict]) -> list[float]:
        return [sum(w * c["features"][k] for k, w in BASELINE_WEIGHTS.items()) for c in cands]


class SimpleRanker:
    """Simple picker (final_simple): comp weight = softmax(-beta . z) over standardized pair features z, fitted to minimize
    price error on completed sales (models/train_simple_picker.py). Scores are scaled by 0.6 so the engine's
    softmax(score / 0.6) gives exactly those weights. The k-means segment gate runs in devsite.pick_comps."""
    kind = "simple"

    def __init__(self, model: dict):
        self.model, self.version, self.name = model, model["version"], "comp_ranker"
        self.idx = model["pair_features"]

    def score(self, cands: list[dict]) -> list[float]:
        m = self.model
        out = []
        for c in cands:
            z = [(c["features"][f] - mu) / sd for f, mu, sd in zip(m["pair_features"], m["pair_mean"], m["pair_std"])]
            out.append(0.6 * -sum(b * x for b, x in zip(m["beta"], z)))
        return out


def simple_model() -> dict | None:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "model_store" / "simple_picker.json"
    if "simple" not in _cache and p.exists():
        _cache["simple"] = json.loads(p.read_text())
    return _cache.get("simple")


class RandomRanker:
    """Evaluation baseline: random scores (seeded, so a run is repeatable). Never used for a seller's valuation."""
    name, version, kind = "comp_ranker", "random", "random"

    def __init__(self, seed: int = 0):
        import random
        self.rng = random.Random(seed)

    def score(self, cands: list[dict]) -> list[float]:
        return [self.rng.random() for _ in cands]


_cache: dict = {}


def get_ranker():
    row = db.one("SELECT version, kind, active FROM model_registry WHERE name = 'comp_ranker'")
    if row and row["active"] and row["kind"] == "simple" and simple_model():
        return SimpleRanker(simple_model())
    return BaselineRanker()


def softmax_weights(scores: list[float], temp: float = 0.6) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    ex = [math.exp((s - m) / temp) for s in scores]
    t = sum(ex)
    return [e / t for e in ex]
