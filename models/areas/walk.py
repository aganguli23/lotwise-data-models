"""Everything chosen from scratch, once a year, by fixed rules, from sales already known 90 days before that year began (2026-12-14).
For every year Y: (1) which gaps count, (2) which learner scores fundamentals, (3) the weights, (4) per area the comp grid to use. Nothing is
carried over from earlier rounds and nobody looks at a result before the next choice.

grids tried: weights   logic     appraisal points as written
                       city      points refined by a regression on the whole city, pulled back to the points
                       area      the city weights refined again on the area alone, pulled back to the city weights
                       free      regression on the whole city from zero
                       trees     CatBoost ranking comps, whole city            areatrees  CatBoost on the area alone
             x adjust 0, 25, 50, 75% of the fundamentals gap (35% limit) x 2, 3, 5 km x 2 or 3 years back x 4 to 8 comps worth 10%, 30% of the best, or 4 to 6 worth 10%
choice: lowest average error on all earlier years, where an area's own result is averaged with the city's as if the city were KAPPA sales; within
0.5% of the best, the simplest grid wins. KAPPA itself is chosen by playing the whole game on 2016 to 2020."""
import itertools, pickle, sys
import multiprocessing as mp
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import t as tdist, wilcoxon
from base import *
import stage2 as S2
LIVE = "fresh" not in sys.argv                    # as installed: the model used in year v learns only from sales before year v-1 (their permits have had a year or more to show up)
YEARS = list(range(2012, NOW - 1)); KAPPAS = (0, 300, 1000, 3000, 10 ** 9); W = {}; USED = YEARS[2:] if LIVE else YEARS[1:]; FROM = D(USED[0], 1, 1); OUT = K.CACHE / "err" / ("areas.pkl" if LIVE else "areas_fresh.pkl")
LAM, CAP, WIN, KS = (0., .25, .5, .75), (2., 3., 5.), (2, 3), ((4, 8, .1), (4, 8, .3), (4, 6, .1)); KIND = ("logic", "city", "area", "free", "trees", "areatrees"); LIM = .3
CONF = [(w, *c) for w in KIND for c in itertools.product(LAM, CAP, WIN, range(3))]; SIMPLE = {k: j for j, k in enumerate(KIND)}

# ---- fundamentals
class Ridge_:
    def T(s, X): z = np.where(np.isfinite(X), (np.clip(X, s.lo, s.hi) - s.m) / s.s, 0); return np.hstack([z, z[:, :22] ** 2 - 1, (~np.isfinite(X[:, :22])).astype(float)])
    def fit(s, X, y):
        from sklearn.linear_model import Ridge
        s.lo, s.hi = np.nanquantile(X, .01, 0), np.nanquantile(X, .99, 0); s.m, s.s = np.nanmean(X, 0), np.nanstd(X, 0); s.m = np.nan_to_num(s.m); s.s[~(s.s > 1e-6)] = 1; s.r = Ridge(30.).fit(s.T(X), y); return s
    def predict(s, X): return s.r.predict(s.T(X))
class Forest:
    def fit(s, X, y):
        from sklearn.ensemble import ExtraTreesRegressor
        s.med = np.nan_to_num(np.nanmedian(X, 0)); s.r = ExtraTreesRegressor(400, min_samples_leaf=3, max_features=.4, n_jobs=3, random_state=0).fit(np.where(np.isfinite(X), X, s.med), y); return s
    def predict(s, X): return s.r.predict(np.where(np.isfinite(X), X, s.med))
LEARN = {"CatBoost": S2.Direct, "random forest": Forest, "ridge": Ridge_}

def learn(v, day, known):
    """the sales a model used in year v may learn from"""
    return (known < D(v, 1, 1) - LEAD) & ((day < D(v - 1, 1, 1)) if LIVE else True)

def yearly_scores(Q, i, day, known, years=None):
    years = years or YEARS
    TR = S2.trend_table([q["t"] for q in Q]); X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y = np.array([q["a"] for q in Q]); H = {}
    def one(n, v): lo, hi = D(v, 1, 1), D(v + 1, 1, 1) if v < years[-1] else 10 ** 9; t, b = learn(v, day, known) & (day < END), (day >= lo) & (day < hi); return n, b, LEARN[n]().fit(X[t], y[t]).predict(X[b])
    for n in LEARN: H[n] = np.full(len(A["y"]), np.nan)
    for n, b, v in Parallel(4, prefer="threads")(delayed(one)(n, v) for n in LEARN for v in years): H[n][i[b]] = v
    H["CatBoost + forest"] = (H["CatBoost"] + H["random forest"]) / 2; return H, X, y

# ---- which gaps count
def corr(a):
    from scipy.stats import rankdata
    q, h = W["Q"][a], W["h"]; m = (q["X"][:, 0] <= 3) & (q["X"][:, 1] <= 3)
    if m.sum() < 12 or not np.isfinite(h[q["i"]]): return None
    g = np.abs(h[q["c"][m]] - h[q["i"]]); Z = np.column_stack([np.abs(q["y"][m] - q["a"]), q["X"][m], np.where(np.isfinite(g), g, .35)]); Z = np.apply_along_axis(rankdata, 0, Z); Z -= Z.mean(0); s = Z.std(0); s[s < 1e-9] = np.inf; return (Z.T @ Z / len(Z)) / np.outer(s, s)

def choose_gaps(C, qtr):
    """forward: distance and time are always in (no appraisal goes without them); add the gap with the strongest link to the price gap left over, by quarter, at 1% false discovery"""
    M = np.array([np.mean([C[a] for a in np.nonzero(qtr == u)[0]], 0) for u in np.unique(qtr) if (qtr == u).sum() >= 12]); n = C[0].shape[0]; keep = [1 + GAPS.index("dist_km"), 1 + GAPS.index("years_before")]
    while len(keep) < 14:
        R = M + 1e-3 * np.eye(n); S = R - R[:, :, keep] @ np.linalg.solve(R[:, keep][:, :, keep], R[:, keep]); d = np.sqrt(np.maximum(np.einsum("qii->qi", S), 1e-6)); r = S[:, 0] / (d[:, :1] * d); r[:, keep] = 0; r = r[:, 1:] * SIGN; m, sd = r.mean(0), r.std(0, ddof=1); tt = np.where(sd > 1e-9, m / (sd / np.sqrt(len(r))), 0); j = int(np.argmax(tt)); p = tdist.sf(tt[j], len(r) - 1) * (n - 1 - len(keep))
        if p > .01: break
        keep.append(j + 1)
    return [k - 1 for k in keep]

# ---- weights
def stack(qs):
    n = np.array([len(q[1]) for q in qs]); return np.concatenate([q[0] for q in qs]).astype(float), np.concatenate([q[1] for q in qs]), np.array([q[2] for q in qs]), n
def fit(qs, b0, sg, l2, ms=None):
    X, y, a, n = stack(qs); mu, sd = ms or (X.mean(0), np.where(X.std(0) < 1e-9, 1, X.std(0))); Z = (X - mu) / sd; st, qi = np.r_[0, np.cumsum(n)[:-1]], np.repeat(np.arange(len(qs)), n)
    def f(b):
        s = -Z @ b; e = np.exp(s - np.maximum.reduceat(s, st)[qi]); w = e / np.add.reduceat(e, st)[qi]; p = np.add.reduceat(w * y, st); r = p - a; k = .6; dr = np.where(np.abs(r) < k, 2 * r, 2 * k * np.sign(r))
        return np.where(np.abs(r) < k, r ** 2, 2 * k * np.abs(r) - k ** 2).mean() + l2 * ((b - b0) ** 2).sum(), (-(w * (y - p[qi]) * dr[qi]) @ Z) / len(a) + 2 * l2 * (b - b0)
    b = minimize(f, b0.copy(), jac=True, method="L-BFGS-B", bounds=[(0, None) if g > 0 else (None, 0) for g in sg], options={"maxiter": 300}).x; return mu, sd, b
def value(s, y, k):
    lo, hi, tau = KS[k]; o = np.argsort(-s, kind="stable"); w = np.exp(s[o] - s[o[0]]); n = int(np.clip((w >= tau).sum(), lo, hi)); o, w = o[:n], w[:n]; return float(w @ y[o] / w.sum()), o, w / w.sum()

def view(q, h, G, cap, win, lam):
    m = pool(q, cap, win); g = h[q["i"]] - h[q["c"][m]]; ok = np.isfinite(g); X = np.column_stack([q["X"][m], np.where(ok, np.abs(g), .35)])[:, G]; return X, q["y"][m] + LIM * np.tanh(lam * np.where(ok, g, 0) / LIM), q["a"], m

def linear(job):
    """one year, one pool and adjustment: the four regression style weights, errors for the year's sites"""
    v, cap, win, lam = job; Q, day, known, ar = W["Q"], W["day"], W["known"], W["ar"]; h, G = W["H"][W["pick"][v][0]], W["pick"][v][1]; lo, hi = D(v, 1, 1), D(v + 1, 1, 1); T = np.nonzero(learn(v, day, known) & (day >= D(2012, 1, 1)))[0]; N = np.nonzero((day >= lo) & (day < hi))[0]
    tv = {a: view(Q[a], h, G, cap, win, lam) for a in T}; tr = [a for a in T if len(tv[a][1]) >= 4]; b0, sg = LOGIC[G] / .6, SIGN[G]; X, *_ = stack([tv[a] for a in tr]); ms = X.mean(0), np.where(X.std(0) < 1e-9, 1, X.std(0)); M = {"logic": [(*ms, b0)] * 3}; c = fit([tv[a] for a in tr], b0, sg, .003, ms); M["city"] = [c] * 3; M["free"] = [fit([tv[a] for a in tr], np.zeros(len(G)), sg, .001, ms)] * 3
    M["area"] = [fit([tv[a] for a in tr if ar[a] == r], c[2], sg, .01, ms) if sum(ar[a] == r for a in tr) >= 60 else c for r in range(3)]; out = []
    for a in N:
        X, y, t, _ = view(Q[a], h, G, cap, win, lam)
        if len(y) < 1: continue
        for k, m in M.items(): mu, sd, b = m[ar[a]]; s = -((X - mu) / sd) @ b; out += [(a, CONF.index((k, lam, cap, win, j)), value(s, y, j)[0] - t) for j in range(3)]
    return out

def trees(job):
    v, who = job; from catboost import CatBoostRanker, Pool
    Q, day, known, ar = W["Q"], W["day"], W["known"], W["ar"]; h, G = W["H"][W["pick"][v][0]], W["pick"][v][1]; lo, hi = D(v, 1, 1), D(v + 1, 1, 1); T = [a for a in np.nonzero(learn(v, day, known) & (day >= D(2012, 1, 1)))[0] if who < 0 or ar[a] == who]; N = [a for a in np.nonzero((day >= lo) & (day < hi))[0] if who < 0 or ar[a] == who]
    tv = [x for x in (view(Q[a], h, G, 3., 2, 0.) for a in T) if len(x[1]) >= 5]; X, y, t, n = stack(tv); g = np.repeat(np.arange(len(tv)), n); e = np.abs(y - t[g]); lab = np.select([e < .1, e < .2, e < .35, e < .6], [4, 3, 2, 1], 0)
    ms = [CatBoostRanker(loss_function="YetiRank", iterations=200, depth=4, l2_leaf_reg=15, learning_rate=.05, random_seed=s, verbose=0, thread_count=4).fit(Pool(X, lab, group_id=g)) for s in range(2)]; out = []
    for cap, win in itertools.product(CAP, WIN):
        V = [view(Q[a], h, G, cap, win, 0.) for a in N]; V = [(a, x) for a, x in zip(N, V) if len(x[1])]; n = [len(x[1]) for _, x in V]; P_ = np.concatenate([x[0] for _, x in V]); s = np.split(np.mean([m.predict(P_) for m in ms], 0) / .6, np.cumsum(n)[:-1])
        for (a, x), z in zip(V, s):
            q = Q[a]; gg = h[q["i"]] - h[q["c"][x[3]]]; gg = np.where(np.isfinite(gg), gg, 0)
            for lam in LAM: yy = x[1] + LIM * np.tanh(lam * gg / LIM); out += [(a, CONF.index(("trees" if who < 0 else "areatrees", lam, cap, win, j)), value(z, yy, j)[0] - x[2]) for j in range(3)]
    return out

# ---- choosing
def pick(E, ar, use, kappa):
    """best grid for each area from the error table of the sites in `use`"""
    e = np.abs(E[use]); r = ar[use]; city = np.nanmean(e, 0); out = []
    for k in range(3):
        n = (r == k).sum(); s = city if kappa >= 10 ** 9 else (n * np.nanmean(e[r == k], 0) + kappa * city) / (n + kappa); s = np.where(np.isfinite(s), s, 9); near = np.nonzero(s <= s.min() * 1.005)[0]; out.append(int(min(near, key=lambda c: (SIMPLE[CONF[c][0]], s[c]))))
    return out
def play(E, day, known, ar, years, kappa):
    e, log = np.full(len(day), np.nan), {}
    for v in years:
        lo = D(v, 1, 1); now = (day >= lo) & (day < D(v + 1, 1, 1)); c = pick(E, ar, learn(v, day, known) & (day >= FROM), kappa); log[v] = c
        for k in range(3): z = now & (ar == k); e[z] = E[z, c[k]]
    return e, log
say = lambda c: f"{c[0]}, adjust {int(c[1]*100)}%, {c[2]:.0f} km, {c[3]} yrs, {KS[c[4]][0]} to {KS[c[4]][1]} at {int(KS[c[4]][2]*100)}%"

def build():
    Q, i, day, known, ar = sites(2010 if LIVE else 2011); print(len(Q), "sites, test", (day >= CUT).sum(), flush=True); H, _, y = yearly_scores(Q, i, day, known); W.update(Q=Q, day=day, known=known, ar=ar, H=H, pick={}); qtr = day // 91
    for v in USED:
        prior = learn(v, day, known) & np.isfinite(H["ridge"][i]); best = min(H, key=lambda n: np.abs(H[n][i[prior]] - y[prior]).mean()) if prior.sum() else "CatBoost"; print(v, {n: round(float(np.abs(H[n][i[prior]] - y[prior]).mean()), 4) for n in H}); W["pick"][v] = [best, None]
    for n in {p[0] for p in W["pick"].values()}:
        W["h"] = H[n]
        with mp.get_context("fork").Pool(12) as p: C = p.map(corr, range(len(Q)), chunksize=40)
        for v in USED:
            if W["pick"][v][0] != n: continue
            u = np.array([a for a in np.nonzero(learn(v, day, known) & (day >= D(2012, 1, 1)))[0] if C[a] is not None]); W["pick"][v][1] = choose_gaps([C[a] for a in u], qtr[u])
    for v, (n, G) in W["pick"].items(): print(v, n, "|", ", ".join(GAPS[g] for g in G), flush=True)
    E = np.full((len(Q), len(CONF)), np.nan); jobs = [(v, c, w, l) for v in USED for c in CAP for w in WIN for l in LAM]
    with mp.get_context("fork").Pool(13) as p:
        for out in p.imap_unordered(linear, jobs):
            for a, c, e in out: E[a, c] = e
    print("regressions done", flush=True)
    for out in Parallel(3, prefer="threads")(delayed(trees)((v, w)) for v in USED for w in (-1, 0, 1, 2)):
        for a, c, e in out: E[a, c] = e
    pickle.dump(dict(E=E, i=i, day=day, known=known, ar=ar, H=H, pick=W["pick"]), open(OUT, "wb")); print("saved", flush=True)

if __name__ == "__main__": build()
