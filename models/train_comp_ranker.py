"""Train the fee comp picker (CatBoost YetiRank on lot-profile PCA + pair features) and export it as pure Python.

Each training "query" is a development-site sale (comp universe v2: a sale followed by an NB/DM filing) treated as a subject
valued on its sale date. Its candidates are the comps that qualified THEN: sold within the 2 years before, permit filed
before that date, frontage >= 25 ft and 0.5x-2x (widened only if fewer than 5), not a 3 SD outlier, own lot excluded.
Label (0-4): how well the candidate's NTA-normalized $/BSF predicts the subject's actual $/BSF (|log ratio| bins), or a
seller/team comp edit where one exists.

Evaluation on the newest 20% of queries: median |log(predicted / actual)| of the 5-comp value for
  random       5 random eligible comps, equal weights, averaged over 20 draws  (the baseline)
  similarity   the hand-weighted score (live fallback)
  trained      this model
with paired bootstrap 95% intervals on the difference. Activation (--activate-if-better): the trained model must beat random
with the whole interval below zero, and be no worse than similarity.

  cd lotwise/final/api && ../models/.venv/bin/python ../models/train_comp_ranker.py [--activate-if-better]"""
import argparse
import json
import math
import random
import statistics
import sys
from datetime import date

from _common import MODEL_STORE, open_db

db = open_db()
from lotwise.calibration import subject_from_sale  # noqa: E402
from lotwise.engines import comps as C  # noqa: E402
from lotwise.engines import params  # noqa: E402
from lotwise.engines.ranker import BaselineRanker, baseline_score, softmax_weights  # noqa: E402


def auto_label(cand_norm: float, subj_ppbsf: float) -> int:
    err = abs(math.log(max(cand_norm, 1) / max(subj_ppbsf, 1)))
    return 4 if err < 0.10 else 3 if err < 0.20 else 2 if err < 0.35 else 1 if err < 0.60 else 0


def build(year_from: int, labels: str, max_queries: int | None):
    # no multiple on land $/BSF (2026-12-03): labels compare each comp's own $/BSF with the sale's own $/BSF
    overrides = {}
    for o in db.all("""SELECT v.subject->>'bbl' bbl, o.sale_id, o.action FROM comp_overrides o JOIN valuations v ON v.id = o.valuation_id"""):
        overrides[(o["bbl"], o["sale_id"])] = 0 if o["action"] == "remove" else 4
    sales = db.all("""SELECT * FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
                      WHERE usable_for_model AND NOT ppbsf_outlier AND lat IS NOT NULL AND sale_year >= %s ORDER BY sale_date""",
                   (year_from,))
    if max_queries:
        sales = sales[-max_queries:]
    cfg = params.setting("comp_rules")
    pcs = {r["bbl"]: list(r["pcs"]) for r in db.all("SELECT bbl, pcs FROM lot_profiles WHERE pcs IS NOT NULL")}
    queries = []
    for n, s in enumerate(sales):
        subj = subject_from_sale(s)
        subj["lotfront"] = s.get("lotfront")
        subj["pcs"] = pcs.get(s["primary_bbl"])
        cands = []
        for wf in (0, 1, 2):
            cands = C.candidates(subj, as_of=str(s["sale_date"]), min_n=int(cfg["min_candidates"]), exclude_bbl=s["primary_bbl"],
                                 years=float(cfg["window_years"]), frontage_widen=wf)
            if len(cands) >= 5:
                break
        if len(cands) < 5:
            continue
        target = float(s["price_per_bsf"])          # no multiple on land $/BSF: comps and subject at their own $/BSF
        rows = []
        for c in cands:
            norm = float(c["price_per_bsf"])
            lab = auto_label(norm, target)
            if labels in ("overrides", "both") and (s["primary_bbl"], c["sale_id"]) in overrides:
                lab = overrides[(s["primary_bbl"], c["sale_id"])]
            elif labels == "overrides":
                continue
            rows.append({"x": [c["features"][k] for k in C.FEATURES], "y": lab, "norm": norm, "f": c["features"]})
        queries.append({"sale_id": s["sale_id"], "date": s["sale_date"], "target": target, "rows": rows})
        if n % 500 == 0:
            print(f"  built {n}/{len(sales)} queries", flush=True)
    return queries


def per_query_errors(queries, score_fn, top_k: int, equal_weights: bool = False) -> list[float]:
    errs = []
    for q in queries:
        scores = score_fn(q["rows"])
        top = sorted(zip(scores, q["rows"]), key=lambda t: t[0], reverse=True)[:top_k]
        w = [1 / len(top)] * len(top) if equal_weights else softmax_weights([s for s, _ in top])
        pred = math.exp(sum(wi * math.log(max(r["norm"], 1)) for wi, (_, r) in zip(w, top)))
        errs.append(abs(math.log(pred / q["target"])))
    return errs


def random_errors(queries, top_k, draws=20) -> list[float]:
    """Per query, the mean error over `draws` random 5-comp picks."""
    acc = [0.0] * len(queries)
    for d in range(draws):
        rng = random.Random(1000 + d)
        for i, e in enumerate(per_query_errors(queries, lambda rows: [rng.random() for _ in rows], top_k, equal_weights=True)):
            acc[i] += e / draws
    return acc


def boot_diff(a: list[float], b: list[float], n=2000) -> tuple[float, float, float]:
    """Median of (a - b) per query difference of medians, with a 95% paired bootstrap interval."""
    rng = random.Random(7)
    idx = range(len(a))
    stats_ = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        stats_.append(statistics.median([a[i] for i in s]) - statistics.median([b[i] for i in s]))
    stats_.sort()
    return statistics.median(a) - statistics.median(b), stats_[int(0.025 * n)], stats_[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["auto", "overrides", "both"], default="both")
    ap.add_argument("--year-from", type=int, default=2018)
    ap.add_argument("--max-queries", type=int)
    ap.add_argument("--iterations", type=int, default=800)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the training queries instead of using the cache")
    ap.add_argument("--activate-if-better", action="store_true")
    ap.add_argument("--mode", choices=["corrected", "standalone"], default="corrected",
                    help="corrected (default): CatBoost learns a correction on top of the hand-weighted score; standalone: CatBoost alone")
    ap.add_argument("--force-activate", action="store_true", help="activate the trained model even if it misses the gate (recorded in metrics)")
    a = ap.parse_args()

    import pickle
    cache = MODEL_STORE.parent.parent.parent / "pipelines" / ".cache" / f"ranker_queries_{a.year_from}_{a.labels}.pkl"
    if cache.exists() and not a.rebuild:
        queries = pickle.load(open(cache, "rb"))
    else:
        queries = build(a.year_from, a.labels, a.max_queries)
        cache.parent.mkdir(exist_ok=True)
        pickle.dump(queries, open(cache, "wb"))
    queries.sort(key=lambda q: q["date"])
    cut = int(len(queries) * 0.8)
    train, test = queries[:cut], queries[cut:]
    vcut = int(len(train) * 0.85)
    fit, val = train[:vcut], train[vcut:]
    K = int(params.setting("comp_rules")["fee_k"])
    e_rand = random_errors(test, K)
    sim = BaselineRanker()
    e_sim = per_query_errors(test, lambda rows: sim.score([{"features": r["f"]} for r in rows]), K)
    info = {"queries": len(queries), "candidate_rows": sum(len(q["rows"]) for q in queries), "train": len(train), "test": len(test),
            "test_period": [str(test[0]["date"]), str(test[-1]["date"])] if test else None,
            "random_median_error": round(statistics.median(e_rand), 4), "similarity_median_error": round(statistics.median(e_sim), 4)}
    print(json.dumps(info, indent=1), flush=True)
    if a.dry_run:
        return
    from catboost import CatBoostRanker, Pool

    corrected = a.mode == "corrected"

    def hand(r):
        return baseline_score(r["f"])

    def pool(qs):
        X, y, g, b = [], [], [], []
        for i, q in enumerate(qs):
            for r in q["rows"]:
                X.append(r["x"]); y.append(r["y"]); g.append(i); b.append(hand(r))
        return Pool(X, y, group_id=g, feature_names=list(C.FEATURES), baseline=b if corrected else None)

    model = CatBoostRanker(loss_function="YetiRank", iterations=a.iterations, depth=a.depth, l2_leaf_reg=10, learning_rate=0.05,
                           random_seed=7, verbose=0, od_type="Iter", od_wait=80)
    model.fit(pool(fit), eval_set=pool(val), use_best_model=True)     # early stopping on validation, never on test

    def score(rows):   # the live score: hand score + correction (corrected) or the model alone (standalone)
        raw = model.predict([r["x"] for r in rows])   # raw score of the trees only (no baseline)
        return [float(v) + (hand(r) if corrected else 0.0) for v, r in zip(raw, rows)]

    e_tr = per_query_errors(test, score, K)
    d_rand = boot_diff(e_tr, e_rand)
    d_sim = boot_diff(e_tr, e_sim)
    imp = sorted(zip(C.FEATURES, model.get_feature_importance(type="PredictionValuesChange")), key=lambda t: -t[1])[:12]
    kind = "corrected" if corrected else "trained"
    version = f"{'handweighted-catboost-correction' if corrected else 'catboost-pca-yetirank'}-{date.today().isoformat()}"
    metrics = {**info, "mode": a.mode, "trained_median_error": round(statistics.median(e_tr), 4),
               "trained_minus_random": [round(x, 4) for x in d_rand], "trained_minus_similarity": [round(x, 4) for x in d_sim],
               "best_iteration": model.get_best_iteration(), "top_features": [[k, round(v, 1)] for k, v in imp]}
    print(json.dumps(metrics, indent=1))
    beats_random = d_rand[2] < 0
    beats_hand = d_sim[0] < 0
    print(f"beats random clearly: {beats_random}; beats the hand-weighted score: {beats_hand}")
    metrics["passed_gate"] = bool(beats_random and beats_hand)
    if a.force_activate or (a.activate_if_better and beats_random and beats_hand):
        MODEL_STORE.mkdir(exist_ok=True)
        model.save_model(str(MODEL_STORE / "comp_ranker.py"), format="python")
        db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at)
                  VALUES ('comp_ranker', %s, %s, true, %s, 'models/train_comp_ranker.py', now())
                  ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = EXCLUDED.kind, active = true,
                    metrics = EXCLUDED.metrics, notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (version, kind, db.J(metrics)))
        print("activated", version)
    elif a.activate_if_better:
        db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at)
                  VALUES ('comp_ranker', 'baseline-similarity-v1', 'baseline', false, %s, 'trained candidate did not beat the hand-weighted score', now())
                  ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = 'baseline', active = false,
                    metrics = EXCLUDED.metrics, notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (db.J(metrics),))
        print("not activated: live picker is now the hand-weighted similarity score")
    else:
        print("not activated (dry evaluation)")

if __name__ == "__main__":
    main()
