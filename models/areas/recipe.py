"""This January's models: the same fixed rules as walk.py, run for the current year. Used by ship.py; run alone to see the recipe."""
import pickle
import numpy as np
from sklearn.linear_model import QuantileRegressor
from walk import *
LINES = [j for j, c in enumerate(CONF) if c[0] not in ("trees", "areatrees")]      # the live app installs explainable weights only (the tree rankers never won the yearly pick)

ODD, FLAT = .5, .6          # the two fixes that survived the error rounds (rounds.py): sales priced far from what their own facts suggest count less, and weights are more even

def prepare(v=NOW):
    """sites to date, fundamentals scores where every sale is scored by a model that only knew earlier ones, the gaps and the grid for each area"""
    Z = pickle.load(open(OUT, "rb")); Q, i, day, known, ar = sites(2010, 10 ** 9); n = len(Z["i"]); assert (i[:n] == Z["i"]).all(); TR = S2.trend_table([q["t"] for q in Q])
    X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y = np.array([q["a"] for q in Q]); u = learn(v, day, known) & np.isfinite(Z["H"]["ridge"][i]); best = min(Z["H"], key=lambda m: np.abs(Z["H"][m][i[u]] - y[u]).mean()); h = Z["H"]["CatBoost"].copy(); M = None
    for k in range(v - 1, v + 1): b = (day >= D(k, 1, 1)) & (day < D(k + 1, 1, 1)); M = LEARN["CatBoost"]().fit(X[learn(k, day, known)], y[learn(k, day, known)]); h[i[b]] = M.predict(X[b])
    W.update(Q=Q, day=day, known=known, ar=ar, H={"CatBoost": h}, pick=dict(Z["pick"]), h=h)
    with mp.get_context("fork").Pool(12) as p: C = p.map(corr, range(len(Q)), chunksize=40)
    u = np.array([a for a in np.nonzero(learn(v, day, known) & (day >= D(2012, 1, 1)))[0] if C[a] is not None]); G = choose_gaps([C[a] for a in u], (day // 91)[u]); W["pick"][v] = ["CatBoost", G]
    E = np.full_like(Z["E"], np.nan); E[:, LINES] = Z["E"][:, LINES]; c = pick(E, ar[:n], learn(v, day[:n], known[:n]) & (day[:n] >= FROM), 0); return dict(Z=Z, E=E, Q=Q, i=i, day=day, known=known, ar=ar, h=h, X=X, M=M, G=G, c=c, n=n, best=best)

def weights(v, r, c):
    """(mean, sd, weights) of the gaps for area r in year v"""
    kind, lam, cap, win, _ = CONF[c]; Q, day, known, ar = (W[k] for k in ("Q", "day", "known", "ar")); G = W["pick"][v][1]; h = W["H"]["CatBoost"]; T = np.nonzero(learn(v, day, known) & (day >= D(2012, 1, 1)))[0]; tv = [(a, view(Q[a], h, G, cap, win, lam)) for a in T]; tv = [(a, x) for a, x in tv if len(x[1]) >= 4]; tr = [x for _, x in tv]
    b0, sg = LOGIC[G] / .6, SIGN[G]; X, *_ = stack(tr); ms = X.mean(0), np.where(X.std(0) < 1e-9, 1, X.std(0))
    if kind == "logic": return *ms, b0
    if kind == "free": return fit(tr, np.zeros(len(G)), sg, .001, ms)
    m = fit(tr, b0, sg, .003, ms); own = [x for a, x in tv if ar[a] == r]; return fit(own, m[2], sg, .01, ms) if kind == "area" and len(own) >= 60 else m

def price(a, v, c, m):
    """(value, spread of the comps, how much they differ) of site a"""
    _, lam, cap, win, j = CONF[c]; h = W["H"]["CatBoost"]; G = W["pick"][v][1]; q = W["Q"][a]; X, y, _, k = view(q, h, G, cap, win, lam); odd = np.abs(q["y"][k] - h[q["c"][k]]); s = -((X - m[0]) / m[1]) @ m[2] * FLAT - ODD * 2 * np.maximum(np.where(np.isfinite(odd) & np.isfinite(h[q["i"]]), odd, 0) - .5, 0); p, o, w = value(s, y, j); g = np.abs(h[q["c"][k]] - h[q["i"]]); g = np.where(np.isfinite(g), g, 0); return p, float(np.sqrt(w @ (y[o] - p) ** 2)), float(w @ g[o]), X[o], w

def ranges(R):
    """half width of the range (log) = a + b x spread + c x difference, set on past yearly valuations to hold 2 in 3 sales"""
    day, ar, Q = R["day"][:R["n"]], R["ar"][:R["n"]], R["Q"]; _, log = play(R["E"], day, R["known"][:R["n"]], ar, range(2016, YEARS[-1] + 1), 0); T = []
    for v, c in log.items():
        if W["pick"][v][0] != "CatBoost": W["pick"][v] = ["CatBoost", W["pick"][v][1]]
        for r in range(3):
            m = weights(v, r, c[r])
            for a in np.nonzero((ar == r) & (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1)))[0]: p, s, g, XX, w = price(a, v, c[r], m); T.append((day[a], r, s, g, abs(p - Q[a]["a"]), float((w * XX[:, 0]).sum()), len(w), XX[:, 0].max()))
    T = np.array(T); f = lambda m: (lambda q: [float(q.intercept_), *map(float, q.coef_)])(QuantileRegressor(quantile=.667, alpha=0, solver="highs").fit(T[m, 2:4], T[m, 4])); hw = lambda b, m: np.clip(b[0] + T[m, 2:4] @ b[1:], .15, .9); old, te = T[:, 0] < CUT, T[:, 0] >= CUT; b = f(old)
    print("range set on 2016 to 2020 holds", f"{(T[te, 4] <= hw(b, te)).mean():.0%} of test sales", [f"{(T[te & (T[:, 1] == r), 4] <= hw(b, te & (T[:, 1] == r))).mean():.0%}" for r in range(3)], "| average distance of the comps used (km)", [round(float(T[te & (T[:, 1] == r), 5].mean()), 2) for r in range(3)], "| comps used", [round(float(T[te & (T[:, 1] == r), 6].mean()), 1) for r in range(3)], "| miss", f"{med(T[te, 4]):.1f}%")
    import json; J = K.CACHE / "err" / "areas_test.json"; z = json.loads(J.read_text()); x = lambda m: round(float(med(T[m, 4])), 1); z.update(test_sales=int(te.sum()), test_miss_pct=x(te), test_miss_manhattan_pct=x(te & (T[:, 1] == 0)), test_miss_brooklyn_pct=x(te & (T[:, 1] == 1)), test_miss_other_pct=x(te & (T[:, 1] == 2)), test_miss_mn_bk_pct=x(te & (T[:, 1] < 2))); J.write_text(json.dumps(z)); print(z)
    return f(T[:, 0] > 0)

if __name__ == "__main__":
    R = prepare(); print("learner", R["best"], "| gaps", [GAPS[g] for g in R["G"]]); [print(f"{AREAS[r]:15s} {say(CONF[R['c'][r]])}\n   ", {GAPS[g]: round(float(x * .6), 2) for g, x in zip(R["G"], weights(NOW, r, R["c"][r])[2])}) for r in range(3)]; print("range", np.round(ranges(R), 3))
