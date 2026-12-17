"""Can a hard to price site be spotted before it sells? (2026-12-16, quick look on 2008 to 2015 sales.) Walk forward: the miss of each year's sales is predicted from earlier years' misses and facts known before the sale."""
from proven_round import *
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
setup(2008, D(2016, 1, 1)); wide(); Z = A["Z"].astype(float)[G["i"]]; fs = []
for s in range(1, 6):
    f = OUT_ / f"pr_{hashlib.md5(str((json.load(open(OUT_ / 'proven.json'))['columns']['proven only'], s)).encode()).hexdigest()[:14]}.pkl"; fs.append(pickle.load(open(f, "rb"))[0])
e = np.mean(fs, 0); d = G["day"]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], d, side="right") + 2003; ok = np.isfinite(e); a = np.abs(e); H = step1(BASE1 - {9}); dis = np.abs(H[0] - H[1])[G["i"]]; X = np.column_stack([G["X"][:, list(range(35)) + list(range(63, 71))], Z, dis]); p = np.full(len(a), np.nan)
for v in range(2010, 2016):
    t = ok & (G["known"] < D(v, 1, 1) - 90) & (d < D(v, 1, 1)); n = ok & (yr == v); p[n] = np.mean([CatBoostRegressor(iterations=200, depth=4, learning_rate=.05, l2_leaf_reg=30, random_seed=s, verbose=0, thread_count=4, allow_writing_files=False).fit(X[t], np.minimum(a[t], 1.5)).predict(X[n]) for s in range(3)], 0)
m = np.isfinite(p); q, w = p[m], 100 * np.abs(np.expm1(e[m])); big = w > 75; print("sales", m.sum(), "| median miss", round(np.median(w), 1), "| misses over 75%:", round(100 * big.mean(), 1), "%"); print("rank correlation", round(spearmanr(q, w)[0], 3), "| chance a big miss is ranked above an ordinary one", round(roc_auc_score(big, q), 3))
for c in (.05, .1, .2, .3): k = q > np.quantile(q, 1 - c); print(f"flag the hardest {c:.0%}: their median miss {np.median(w[k]):.1f}%, the rest {np.median(w[~k]):.1f}% | big misses caught {100*big[k].sum()/big.sum():.0f}% | flagged ones that really are big misses {100*big[k].mean():.0f}%")
F_ = CatBoostRegressor(iterations=200, depth=4, learning_rate=.05, l2_leaf_reg=30, verbose=0, allow_writing_files=False).fit(X[ok], np.minimum(a[ok], 1.5)); nm = [n for n, cs in ONE_.items() for _ in cs if max(cs) < 35] + list(CAND1) ; print("what it looks at:", [(i, round(v, 1)) for i, v in sorted(enumerate(F_.get_feature_importance()), key=lambda t: -t[1])[:9]])
