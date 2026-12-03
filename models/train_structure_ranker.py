"""Train the structure comp picker (which up-to-3 same-structure deals within 1 mile count first). REAL deals only.

Since 2026-11-23 there are no synthetic comps. Real deals are split by date: the oldest 70% tune the picker's linear weights
(coordinate search, each deal valued as of its own date with itself and its own lot left out), the newest 30% are the
held-out test. Both the baseline weights and the tuned weights are scored on the same held-out deals with the same
NTA multiples (fitted on the training deals only). Activated only if the tuned weights beat the baseline on the held-out
deals for both structures. Export: model_store/structure_ranker.py (pure Python, no dependencies).

  cd lotwise/final/api && ../models/.venv/bin/python ../models/train_structure_ranker.py [--activate-if-better]"""
import argparse
import json
import math
import statistics
from datetime import date

from _common import MODEL_STORE, open_db

db = open_db()
from lotwise import calibrate_v2 as K  # noqa: E402
from lotwise.engines import devsite  # noqa: E402
from lotwise.engines import structure_ranker as SR  # noqa: E402


class Linear:
    kind, version = "trained", "linear"

    def __init__(self, w):
        self.w = w

    def score(self, subject, rows):
        return [sum(self.w.get(k, 0) * SR.features(subject, r)[k] for k in SR.FEATURES) for r in rows]


def real_error(rows_by_s, mults, ranker) -> float:
    """Median |log error| of the comp-anchored structure value over real deals, each valued as of its own date
    without itself or its own lot."""
    devsite.get_structure_ranker = lambda: ranker
    errs = []
    for s, rows in rows_by_s.items():
        m_res, level = mults[s]
        for r in rows:
            near = devsite.structure_comps_near(K.subject_from_comp(r), s, str(r["deal_date"]), exclude_ids=[r["id"]],
                                                include_synthetic=False, exclude_bbls=[r["bbl"]])
            m = m_res.get(r["nta_code"], {}).get("multiple", level)
            pred = devsite.structure_per_unit(s, float(r["engine_base_ppbsf"]), m, near)["per_unit"]
            actual = float(r["comp_metric_value"]) / float(r["comp_metric_sf"])
            if pred > 0 and actual > 0:
                errs.append(abs(math.log(pred / actual)))
    return statistics.median(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activate-if-better", action="store_true")
    a = ap.parse_args()
    train, test, mults = {}, {}, {}
    for s in ("air_rights", "ground_lease"):
        real = db.all("""SELECT * FROM structure_comps WHERE structure = %s AND NOT is_synthetic AND verified AND fit_weight > 0
                           AND implied_multiple > 0 AND coalesce(detail->>'base_quality', 'ok') = 'ok'
                         ORDER BY deal_date, id""", (s,))
        cut = int(len(real) * 0.7)
        train[s], test[s] = real[:cut], real[cut:]
        mults[s] = K.structure_multiples_from(train[s], s)
        print(f"{s}: {len(train[s])} train deals, {len(test[s])} held-out deals", flush=True)
    w = dict(SR.BASELINE)
    best = real_error(train, mults, Linear(w))
    print(f"train error, baseline weights: {best:.4f}", flush=True)
    for rnd in range(2):
        for k in SR.FEATURES:
            for step in (-0.5, -0.25, 0.25, 0.5):
                cand = dict(w)
                cand[k] = round(cand.get(k, 0) + step, 3)
                e = real_error(train, mults, Linear(cand))
                if e < best - 1e-4:
                    best, w = e, cand
        print(f"round {rnd + 1}: train error {best:.4f}", flush=True)
    base_t = {s: round(real_error({s: test[s]}, mults, SR.Baseline()), 4) for s in test}
    tuned_t = {s: round(real_error({s: test[s]}, mults, Linear(w)), 4) for s in test}
    better = all(tuned_t[s] <= base_t[s] for s in test) and tuned_t != base_t
    metrics = {"train_error": round(best, 4), "heldout_baseline": base_t, "heldout_trained": tuned_t, "weights": w,
               "train_deals": {s: len(v) for s, v in train.items()}, "heldout_deals": {s: len(v) for s, v in test.items()}}
    print(json.dumps(metrics, indent=1))
    version = f"linear-real-{date.today().isoformat()}"
    if a.activate_if_better and better:
        (MODEL_STORE / "structure_ranker.py").write_text(
            f'"""Structure comp picker {version}: linear weights tuned on real deals (models/train_structure_ranker.py)."""\n'
            f"FEATURES = {json.dumps(SR.FEATURES)}\nWEIGHTS = {json.dumps([w.get(k, 0) for k in SR.FEATURES])}\n\n\n"
            "def apply_catboost_model(x):\n    return sum(a * b for a, b in zip(WEIGHTS, x))\n")
        db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at)
                  VALUES ('structure_ranker', %s, 'trained', true, %s, 'models/train_structure_ranker.py', now())
                  ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = 'trained', active = true,
                    metrics = EXCLUDED.metrics, notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (version, db.J(metrics)))
        print("activated", version)
    else:
        db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at)
                  VALUES ('structure_ranker', 'baseline-structure-v1', 'baseline', true, %s, 'trained candidate did not beat baseline on held-out real deals', now())
                  ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = 'baseline', metrics = EXCLUDED.metrics,
                    notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (db.J(metrics),))
        print("kept baseline")


if __name__ == "__main__":
    main()
