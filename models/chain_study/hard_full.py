"""Big misses again, now with everything we know about a lot (2026-12-16, mini test): all 246 raw facts, the direct facts, how its similar sales behave, and methods that can find combinations of facts.
Walk forward 2010 to 2015, 2013 to 2015 is the part to read. Saves err/factors/hard_full.json"""
from special_round import *
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
prep("_clean", 2008, D(2016, 1, 1)); V = versions("_clean")["new, one voice"]; S_ = details(V, range(2008, 2016), (1, 2, 3)); a = np.array(sorted(S_)); B = np.array([S_[k] for k in a]); w = 100 * np.abs(np.expm1(B[:, 0])); d, kn = G["day"][a], G["known"][a]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], d, side="right") + 2003
X = np.column_stack([B[:, 1:], G["X"][a][:, [k for k in range(G["X"].shape[1]) if k not in range(35, 63)]]]); X0 = np.nan_to_num(X, nan=-9); big = w > 75; print(X.shape, "facts per lot", flush=True); R = {}
MK = {"CatBoost, deep": lambda s: CatBoostClassifier(iterations=400, depth=7, learning_rate=.03, l2_leaf_reg=10, random_seed=s, verbose=0, thread_count=5, allow_writing_files=False), "CatBoost, balanced": lambda s: CatBoostClassifier(iterations=300, depth=5, learning_rate=.03, l2_leaf_reg=30, auto_class_weights="Balanced", random_seed=s, verbose=0, thread_count=5, allow_writing_files=False), "random forest style": lambda s: ExtraTreesClassifier(800, min_samples_leaf=8, max_features=.3, class_weight="balanced", n_jobs=5, random_state=s)}
P = {}
for n, mk in MK.items():
    p = np.full(len(a), np.nan)
    for v in range(2010, 2016): t, m = (kn < D(v, 1, 1) - 90) & (d < D(v, 1, 1)), yr == v; p[m] = np.mean([mk(s).fit(X0[t], big[t]).predict_proba(X0[m])[:, 1] for s in range(2)], 0)
    P[n] = p
rk = lambda x: np.argsort(np.argsort(x)) / len(x); P["all three together"] = np.full(len(a), np.nan)
for v in range(2010, 2016): m = yr == v; P["all three together"][m] = np.mean([rk(P[n][m]) for n in MK], 0)
for nm, lo_, hi_ in (("2010-12", 2010, 2012), ("2013-15", 2013, 2015)):
    m = (yr >= lo_) & (yr <= hi_); print(nm, "all", round(np.median(w[m]), 1), "big", round(100 * big[m].mean(), 1))
    for n, p in P.items():
        o = []
        for c in (.1, .15, .2):
            f = np.zeros(len(a), bool)
            for v in range(lo_, hi_ + 1): i = np.nonzero(yr == v)[0]; f[i[np.argsort(-p[i])[:int(round(c * len(i)))]]] = True
            o.append(f"drop {c:.0%}: rest {np.median(w[m & ~f]):.1f}%, caught {100*big[f].sum()/big[m].sum():.0f}%, right {100*big[f].mean():.0f}%, p {mannwhitneyu(w[f], w[m & ~f]).pvalue:.3f}")
        R[f"{nm} {n}"] = [float(roc_auc_score(big[m], p[m])), o]; print(f"  {n:22s} auc {R[f'{nm} {n}'][0]:.3f} | " + " | ".join(o), flush=True)
json.dump(R, open(OUT_ / "hard_full.json", "w"), indent=1)
