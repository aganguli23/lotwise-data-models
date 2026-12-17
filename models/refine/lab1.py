"""Round 1: which learner gives the best fundamentals score? Each scores every sale using only sales known 90 days before its year."""
import pickle
import numpy as np
from joblib import Parallel, delayed
import core as K, stage2 as S2, grid as G
from core import A, CUT, LEAD, D, med

class Ridge_:
    def T(s, X): z = np.where(np.isfinite(X), (np.clip(X, s.lo, s.hi) - s.m) / s.s, 0); return np.hstack([z, z[:, :22] ** 2 - 1, (~np.isfinite(X[:, :22])).astype(float)])
    def fit(s, X, y):
        from sklearn.linear_model import Ridge
        s.lo, s.hi = np.nanquantile(X, .01, 0), np.nanquantile(X, .99, 0); s.m, s.s = np.nanmean(X, 0), np.nanstd(X, 0); s.s[~(s.s > 1e-6)] = 1; s.r = Ridge(30.).fit(s.T(X), y); return s
    def predict(s, X): return s.r.predict(s.T(X))
class Forest(Ridge_):
    def fit(s, X, y):
        from sklearn.ensemble import ExtraTreesRegressor
        s.med = np.nanmedian(X, 0); s.r = ExtraTreesRegressor(400, min_samples_leaf=3, max_features=.4, n_jobs=3, random_state=0).fit(np.where(np.isfinite(X), X, s.med), y); return s
    def predict(s, X): return s.r.predict(np.where(np.isfinite(X), X, s.med))

def main():
    Q, day, known = G.data(); TR = S2.trend_table([q["t"] for q in Q]); X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y = np.array([q["a"] for q in Q]); i = np.array([q["i"] for q in Q]); cuts = [D(v, 1, 1) for v in range(2012, 2021)] + [CUT]; H = {}
    for n, mk in (("CatBoost", S2.Direct), ("ridge regression", Ridge_), ("random forest", Forest)):
        h = np.full(len(A["y"]), np.nan)
        def one(lo, hi): b, t = (day >= lo) & (day < hi), known < lo - LEAD; return b, mk().fit(X[t], y[t]).predict(X[b])
        for b, v in Parallel(4, prefer="threads")(delayed(one)(a, b) for a, b in zip(cuts, cuts[1:] + [10 ** 9])): h[i[b]] = v
        H[n] = h
    H["forest + CatBoost"] = (H["random forest"] + H["CatBoost"]) / 2; H["all three"] = (H["random forest"] + H["CatBoost"] + H["ridge regression"]) / 3; pickle.dump(H, open(K.CACHE / "err" / "fund.pkl", "wb"))
    tune, conf = (day >= K.YEARS[0]) & (day < K.TUNE_TO), (day >= K.TUNE_TO) & (day < CUT - LEAD); print(f"all {len(Q)} sites, test {(day >= CUT).sum()}, tune 2016-18 n={tune.sum()}, confirm 2019-20 n={conf.sum()}"); cu = K.YEARS
    for n, h in H.items():
        S = G.prep(Q, h, 5., .5, .4); e = np.full(len(Q), np.nan)
        for lo, hi in zip(cu, cu[1:] + [CUT - LEAD]):
            m = G.fit([S[a] for a in np.nonzero((known < lo - LEAD) & (day >= D(2012, 1, 1)))[0]], .01)
            for a in np.nonzero((day >= lo) & (day < hi))[0]:
                if len(S[a]["c"]) >= 4: e[a] = G.value(S[a], m) - y[a]
        f = lambda z, k: f"{med(z[k & np.isfinite(z)]):.1f} {np.abs(z[k & np.isfinite(z)]).mean():.4f}"; d = h[i] - y; print(f"  {n:20s} as the score that picks and adjusts 5 comps: tune {f(e, tune)} confirm {f(e, conf)}   | (score by itself: {f(d, tune)} / {f(d, conf)})")

if __name__ == "__main__": main()
