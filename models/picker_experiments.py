"""Fee comp picker experiments on the same queries and time split as train_comp_ranker.py."""
import json, math, random, sys, statistics
sys.argv = [sys.argv[0]]
import train_comp_ranker as T
from lotwise.engines import comps as C
from lotwise.engines.ranker import BASELINE_WEIGHTS
queries = T.build(2018, "both", None)
queries.sort(key=lambda q: q["date"])
cut = int(len(queries) * 0.8)
train, test = queries[:cut], queries[cut:]
val_cut = int(len(train) * 0.8)
fit, val = train[:val_cut], train[val_cut:]
K = 5
def lin(w):
    return lambda rows: [sum(w.get(k, 0) * r["f"][k] for k in w) for r in rows]
res = {"baseline_test": round(T.valuation_error(test, lin(BASELINE_WEIGHTS), K), 4)}
# (b) linear weights tuned on valuation error: coordinate search on fit, pick by val
w = dict(BASELINE_WEIGHTS)
for k in C.FEATURES:
    w.setdefault(k, 0.0)
best = T.valuation_error(fit, lin(w), K)
for rnd in range(3):
    for k in list(w):
        for step in (-0.4, -0.2, -0.1, 0.1, 0.2, 0.4):
            cand = dict(w); cand[k] = round(cand[k] + step, 3)
            e = T.valuation_error(fit, lin(cand), K)
            if e < best - 1e-4:
                best, w = e, cand
    print("round", rnd, "fit err", round(best, 4), "val err", round(T.valuation_error(val, lin(w), K), 4), flush=True)
res["linear_tuned_val"] = round(T.valuation_error(val, lin(w), K), 4)
res["linear_tuned_test"] = round(T.valuation_error(test, lin(w), K), 4)
res["linear_weights"] = w
# (a) catboost variants
from catboost import CatBoostRanker
def pool(qs):
    from catboost import Pool
    X, y, g = [], [], []
    for i, q in enumerate(qs):
        for r in q["rows"]:
            X.append(r["x"]); y.append(r["y"]); g.append(i)
    return Pool(X, y, group_id=g, feature_names=list(C.FEATURES))
for loss, depth, l2 in (("YetiRank", 4, 10), ("PairLogit", 4, 10), ("QueryRMSE", 4, 10), ("YetiRank", 3, 30)):
    m = CatBoostRanker(loss_function=loss, iterations=500, depth=depth, l2_leaf_reg=l2, learning_rate=0.05, random_seed=7, verbose=0)
    m.fit(pool(fit), eval_set=pool(val), use_best_model=True)
    f = lambda rows: list(m.predict([r["x"] for r in rows]))
    res[f"cb_{loss}_d{depth}_l2{l2}"] = {"val": round(T.valuation_error(val, f, K), 4), "test": round(T.valuation_error(test, f, K), 4)}
print(json.dumps(res, indent=1))
