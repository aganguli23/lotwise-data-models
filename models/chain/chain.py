"""The learned comp model (2026-12-14): a chain of trained parts whose output is still a weighted average of 4 to 8 real, adjusted sales.

  1 fundamentals   CatBoost. log $/BSF a lot's own facts suggest (shared with models/areas, every sale scored by a model that only knew earlier ones)
  2 validation     CatBoost. How noisy a sale's price is as evidence: from facts about that sale alone, predicts how far it lands from the sites around it
  3 adjustment     linear. What each difference between site and comp is worth in log $/BSF. No intercept: an identical lot is not adjusted
  4 similarity     log linear. How much each gap lowers a comp's weight. A bigger gap can never raise it
  5 comp average   softmax weights over the best 4 to 8 sales. Parts 3 and 4 are trained TOGETHER through this average, on the final price error.
                   One city model with an offset per area, shrunk toward the city

One clock: the model used in year v learns, in every part, from the WINDOW (7) years of sales right before v, always the same length, and only from sales and
permits known 90 days before that January. Scores that part 2 gives to the sites parts 3 to 5 train on are cross fitted over time blocks, so no part is trained
on a score that already knew the answer. (windows.py compares other lengths. The design itself was chosen on 2016 to 2020.)
Fixed by definition, not learned: same borough, 5 km and 5 years at most, frontage over 25 ft, 4 to 8 comps."""
import json, pickle, sys
import multiprocessing as mp
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "areas"))
from walk import *
from walk import sites as _sites
PRE, TEST = range(2016, 2021), range(2021, 2025); MID = D(2019, 1, 1); g_ = lambda e: 100 * np.expm1(np.nanmedian(np.abs(e))); mae = lambda e: float(np.nanmean(np.abs(e)))
DIFF = ["fundamentals", "lbsf", "lland", "lfront", "far", "far_up", "ratio", "asis", "lav", "lots", "level", "vacant", "time"]          # site minus comp
CURVE = ["dist_km", "years_before", "size_gap", "front_gap", "fundamentals_gap"]                                                     # also in logs, so the data can choose the shape
SIM = GAPS + [f"log {k}" for k in CURVE]
# The factor universe, settled on 2003 to 2015 sales (2026-12-16, chain_study/): which inputs each step may use, by position in the full lists. Every one has a study, a standard or a data test behind it. Written by universe.py
UNI = json.loads((Path(__file__).resolve().parent / "universe.json").read_text())
LIMIT = UNI["limit_km"]; TOPICS = UNI["topics"]; LOGS = UNI["log"]                                                # no sale farther than 1.5 miles. Step 4 compares two lots on topics, each with one voice
F = {}; WINDOW = 7; BY_YEAR = {}                    # BY_YEAR: every year's fundamentals model of the last fundamentals() call
def learn(v, day, known):
    """the sales a model used in year v may learn from"""
    return (known < D(v, 1, 1) - LEAD) & (day >= D(v, 1, 1) - round(WINDOW * 365.25))

def flat(Q, i, h, hs=None):
    """one row per (site, possible comp): gaps, differences, comp facts. hs: scores of the sites, when they differ from their scores as comps"""
    hs = h[i] if hs is None else hs
    n = np.array([len(q["c"]) for q in Q]); s = np.repeat(np.arange(len(Q)), n); c = np.concatenate([q["c"] for q in Q]); si = i[s]; t = np.repeat([q["t"] for q in Q], n); X = np.concatenate([q["X"] for q in Q]).astype(np.float64)
    global S_OF
    S_OF = s; nz = lambda v: np.where(np.isfinite(v), v, 0); g = hs[s] - h[c]; X = np.column_stack([X, np.where(np.isfinite(g), np.abs(g), .35)]); X = np.hstack([X, np.log(X[:, [GAPS.index(k) for k in CURVE]] + .1)]); flip = np.array([-1. if k in ALIKE else 1. for k in SIM]); X *= flip
    lv = np.concatenate([[K.LV[q["t"]].get(m, np.nan) for m in A["nta"][q["c"]]] for q in Q]); ls = np.repeat([K.LV[q["t"]].get(A["nta"][a], np.nan) for q, a in zip(Q, i)], n); vac = (A["cls"] == "vacant").astype(float); age = (t - A["day"][c]) / 365.25
    dd = np.column_stack([nz(g)] + [nz(A[k][si] - A[k][c]) for k in DIFF[1:10]] + [nz(ls - lv), vac[si] - vac[c], age]); dd[:, 4] = np.clip(dd[:, 4], -8, 8)
    y = A["y"][c]; own = np.full(len(A["y"]), np.nan); ow = own.copy()
    for k in range(len(own)):
        z = S2.own_last(k, A["day"][k] - 30)
        if z: own[k], ow[k] = np.log(z[1] / A["bsf"][k]), (A["day"][k] - z[0]) / 365.25
    F.update(own=own, own_years=ow)
    V = np.column_stack([y - h[c], y - lv, y - A["lav"][c], y - A["asis"][c], y - own[c], ow[c], y, A["lots"][c], np.maximum(A["permit"][c] - A["day"][c], 0) / 365.25, A["lbsf"][c], A["far"][c], A["ratio"][c], np.log(A["price"][c]), vac[c], A["units"][c], age, A["boro"][c] == "Manhattan", A["boro"][c] == "Brooklyn"]).astype(float)
    tp, sc = topics(X)
    return dict(n=n, s=s, c=c, X=X, TP=tp, scale=sc, D=dd, y=y, V=V, a=np.array([q["a"] for q in Q]), st=np.r_[0, np.cumsum(n)[:-1]])
def topics(X):
    """(one number per topic and pair: the average of its gaps, each divided by its usual spread, the spreads). Distance, date, sizes and the fundamentals gap count on a log scale. The spreads are fixed on sites before 2008"""
    old = F["day"][S_OF] < D(2008, 1, 1); out, sc = [], {}
    for t, ks in TOPICS.items():
        M = []
        for k in ks: g = X[:, GAPS.index(k)]; g = np.log(g + .1) if k in LOGS else g; sc[k] = max(float(g[old].std()), 1e-9); M.append(g / sc[k])
        out.append(np.mean(M, 0))
    return np.column_stack(out), sc
VN = ["price vs fundamentals", "price vs neighborhood", "price vs city value", "price vs building value", "price vs own last sale", "years since own last sale", "price per BSF", "lots in sale", "permit lag", "size", "density", "built ratio", "total price", "vacant", "homes", "age of sale", "Manhattan", "Brooklyn"]

def rows(ids):
    m = np.zeros(len(F["n"]), bool); m[ids] = True; return np.nonzero(m[F["s"]])[0]

# ---- part 2
def recency(ids):
    """training weight of every site: all the same, unless F["rec"] (a function of ids) is set by a test"""
    return F["rec"](ids) if F.get("rec") else np.ones(len(ids))
def seen(r, pair): return np.hstack([F["V"][r], F["X"][r], SALE["x"][F["c"][r]]])[:, UNI["sale"]] if pair else F["V"][r]
def noise_fit(ids, pair=False, k=30):
    """target: log distance between the site's price and this sale's, each measured against its own fundamentals, on the k closest sales of every site"""
    from catboost import CatBoostRegressor
    r = rows(ids); o = np.lexsort((F["X"][r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; pos = np.arange(len(r)) - np.searchsorted(b, b); r = r[pos < k]; e = F["a"][F["s"][r]] - F["y"][r] - F["D"][r, 0]; w = 1 / np.minimum(F["n"][F["s"][r]], k); z = np.ones(len(F["n"])); z[ids] = recency(ids); w = w * z[F["s"][r]]
    return CatBoostRegressor(iterations=250, depth=4, learning_rate=.05, l2_leaf_reg=30, loss_function="RMSE", random_seed=0, verbose=0, thread_count=3).fit(seen(r, pair), np.log(np.abs(e) + .05), sample_weight=w)
def validation(v, pair=False):
    """(scores of every row of the sites year v trains on, cross fitted over 4 time blocks, and of the sites of year v; the model)"""
    T = np.nonzero(learn(v, F["day"], F["known"]) & (F["day"] >= D(K.FROM + 2, 1, 1)) & (F["n"] >= 4))[0]; N = np.nonzero((F["day"] >= D(v, 1, 1)) & (F["day"] < D(v + 1, 1, 1)) & (F["n"] >= 4))[0]; q = np.full(len(F["s"]), np.nan); bl = np.array_split(T, 4)
    for b in bl: r = rows(b); q[r] = noise_fit(np.setdiff1d(T, b), pair).predict(seen(r, pair))
    m = noise_fit(T, pair); r = rows(N)
    if len(r): q[r] = m.predict(seen(r, pair))
    return v, T, N, q, m

# ---- parts 3 to 5, trained together
def segment(ids):
    r = rows(ids); n = F["n"][ids]; return r, n, np.r_[0, np.cumsum(n)[:-1]], np.repeat(np.arange(len(ids)), n)
def top(s, st, n, qi, k):
    o = np.lexsort((-s, qi)); pos = np.arange(len(s)) - st[qi]; return o[pos < k]
def weigh(s, y, worth=.1, equal=True):
    """the best 4, up to 8 while a comp earns `worth` of the best one's weight. The picked sales then count the same: learned weights were no better (final_test.py)"""
    o = np.argsort(-s, kind="stable")[:8]; w = np.exp(s[o] - s[o[0]]); k = max(4, int((w >= worth).sum())); o, w = o[:k], w[:k]; return o, np.full(k, 1 / k) if equal else w / w.sum()

def design(r, q, cfg):
    X = F["TP"][r]; c = {"fund": [0], "facts": list(range(10)), "all": list(range(len(DIFF))), "drift": [0, len(DIFF)]}[cfg["adj"]]      # facts: everything but neighborhood level, vacancy and time
    return np.column_stack([X] + [q[k][r] for k in cfg["val"]]) if cfg["val"] else X, F["D"][r][:, c]
def train(T, q, cfg):
    """city weights and adjustments plus an offset per area. Huber loss on the final value, ridge toward zero"""
    r, n, st, qi = segment(T); X, Dd = design(r, q, cfg); y, a, ar = F["y"][r], F["a"][T], F["ar"][T]; p, d = X.shape[1], Dd.shape[1]; mu, sd = X.mean(0), np.where(X.std(0) > 1e-9, X.std(0), 1); lo, hi = np.quantile(Dd, .005, 0), np.quantile(Dd, .995, 0); ds = np.where(Dd.std(0) > 1e-9, Dd.std(0), 1)
    wt = recency(T); wt = wt / wt.mean(); Z, E = (X - mu) / sd, np.clip(Dd, lo, hi) / ds; R = ar[qi]; own = np.isfinite(cfg["area"]); m = p + d; th = np.zeros(m * (4 if own else 1)); th[:p] = .15; th[p] = .5 * ds[0]; l2 = cfg["l2"]; la = cfg["area"] if own else 0
    def f(th, idx, g0, gs):
        B = th[:m] + (th[m:].reshape(3, m) if own else 0); B = np.atleast_2d(B); B = np.repeat(B, 3, 0) if len(B) == 1 else B; s = np.empty(len(idx)); ad = np.empty(len(idx)); Ri = R[idx]
        for k in range(3): z = Ri == k; s[z] = -Zi[z] @ B[k, :p]; ad[z] = Ei[z] @ B[k, p:]
        e = np.exp(s - np.maximum.reduceat(s, g0)[gs]); w = e / np.add.reduceat(e, g0)[gs]; yy = yi + ad; v = np.add.reduceat(w * yy, g0); u = v - a; h = .6; dr = np.where(np.abs(u) < h, 2 * u, 2 * h * np.sign(u)) * wt / len(a); G = np.zeros((3, m))
        for k in range(3): z = Ri == k; ww = w[z] * dr[gs[z]]; G[k, :p] = -(ww * (yy[z] - v[gs[z]])) @ Zi[z]; G[k, p:] = ww @ Ei[z]
        loss = (wt * np.where(np.abs(u) < h, u ** 2, 2 * h * np.abs(u) - h ** 2)).mean() + l2 * (th[:m] ** 2).sum(); gr = G.sum(0) + 2 * l2 * th[:m]
        if own: loss += la * (th[m:] ** 2).sum(); gr = np.r_[gr, (G + 2 * la * th[m:].reshape(3, m)).ravel()]
        return loss, gr
    # a gap may never raise a weight: bounds on the city part, offsets may shrink a city weight but the sum is clipped at zero when used
    bd = [(0, None)] * p + [(None, None)] * d + ([(None, None)] * (3 * m) if own else [])
    for k in (60, 20, 8, 8, 8):                     # start wide, then train on the sales that really get picked
        B = th[:m] + (th[m:].reshape(3, m) if own else 0); B = np.atleast_2d(B); B = np.repeat(B, 3, 0) if len(B) == 1 else B; s = np.empty(len(r))
        for c in range(3): z = R == c; s[z] = -Z[z] @ np.maximum(B[c, :p], 0)
        ix = top(s, st, n, qi, k); gs = qi[ix]; g0 = np.r_[0, np.nonzero(np.diff(gs))[0] + 1]; Zi, Ei, yi = Z[ix], E[ix], y[ix]; th = minimize(f, th, args=(ix, g0, gs), jac=True, method="L-BFGS-B", bounds=bd, options={"maxiter": 60}).x
    B = th[:m] + (th[m:].reshape(3, m) if own else 0); B = np.atleast_2d(B); B = np.repeat(B, 3, 0) if len(B) == 1 else B.copy(); B[:, :p] = np.maximum(B[:, :p], 0); return dict(mu=mu, sd=sd, lo=lo, hi=hi, ds=ds, w=B[:, :p], adj=B[:, p:], cfg=cfg)

def value_(N, q, M):
    """(error, comps used, spread, farthest) for the sites N"""
    out = np.full((len(N), 7), np.nan)
    for j, a in enumerate(N):
        r = np.arange(F["st"][a], F["st"][a] + F["n"][a]); X, Dd = design(r, q, M["cfg"]); k = F["ar"][a]; s = -((X - M["mu"]) / M["sd"]) @ M["w"][k]; o, w = weigh(s, None); yy = F["y"][r[o]] + (np.clip(Dd[o], M["lo"], M["hi"]) / M["ds"]) @ M["adj"][k]; p = w @ yy
        out[j] = p - F["a"][a], len(o), np.sqrt(w @ (yy - p) ** 2), w @ np.abs(X[o, 0]), w @ np.abs(X[o, 1]), w @ np.abs(yy - F["y"][r[o]]), w @ np.abs(F["D"][r[o], 0])
    return out

SALE = {}
def site_table(Q, i):
    """every input step 1 may use, for every sale as of 90 days before it. The same facts of a past sale are kept in SALE for step 2"""
    TR = S2.trend_table([q["t"] for q in Q]); X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float)
    with np.errstate(all="ignore"): ls = np.where(A["fmv"] > 0, A["fmv_land"] / np.maximum(np.maximum(A["fmv_land"], A["fmv"] * .45), 1), np.nan)
    z = lambda *k: np.isin(A["fam"], k).astype(float); ow = lambda *k: np.isin(A["owner"], k).astype(float); no = np.zeros(len(i)); raw = A["Z"].astype(float)
    x = np.full((len(A["y"]), 63), np.nan); x[i] = X[:, :63]; SALE["x"] = np.column_stack([x, A["split"], ow("company"), ow("nonprofit", "public", "estate"), z("Manufacturing"), z("Commercial"), raw])
    return np.column_stack([X, A["split"][i], ls[i], no, no, no, z("Residential")[i], z("Commercial")[i], z("Manufacturing")[i], no, raw[i]])
def sites(*a):
    """every lot with the sales that may ever be its comp: within LIMIT, and none priced out of line with similar sales. Those also teach the model nothing (known: never), but their lots are still valued"""
    Q, i, day, known, ar = _sites(*a); Q = [{**q, "c": q["c"][m], "X": q["X"][m], "y": q["y"][m]} for q in Q for m in [(q["X"][:, 0] <= LIMIT) & ~A["odd"][q["c"]]]]; return Q, i, day, np.where(A["odd"][i], 10 ** 9, known), ar
def fundamentals(Q, i, day, known):
    """part 1 for every sale: the year's own window model scores the year's sales. Returns the scores, and the newest model"""
    X = site_table(Q, i)[:, UNI["site"]]; y = np.array([q["a"] for q in Q]); h = np.full(len(A["y"]), np.nan)
    def one(v): t, b = learn(v, day, known), (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1)); m = LEARN["CatBoost"]().fit(X[t], y[t]); return b, m.predict(X[b]) if b.any() else np.empty(0), m
    BY_YEAR.clear()
    for v, (b, p, m) in zip(range(K.FROM + 2, NOW + 1), Parallel(4, prefer="threads")(delayed(one)(v) for v in range(K.FROM + 2, NOW + 1))): h[i[b]] = p; BY_YEAR[v] = m
    return h, m, X
def load():
    Q, i, day, known, ar = sites(2010, 10 ** 9); h, m, X = fundamentals(Q, i, day, known); F.clear(); F.update(day=day, known=known, ar=ar, i=i, h=h); F.update(flat(Q, i, h)); return dict(Q=Q, i=i, day=day, known=known, ar=ar, h=h, M=m, X=X)
CFGS = {f"{' + '.join(v) or 'no'} validation, {a} adjustment, ridge {l}, area {r}": {"val": v, "adj": a, "l2": l, "area": r} for v in ((), ("sale",), ("pair",), ("sale", "pair")) for a in ("fund", "facts") for l in (1e-3, 3e-3, 1e-2) for r in (3e-3, 1e-2, 3e-2)}

def build(years):
    """{year: (training sites, year's sites, {kind: scores}, {kind: model})}"""
    R = Parallel(5, prefer="threads")(delayed(lambda v, p: (p, validation(v, p)))(v, p) for v in years for p in (False, True)); return {v: (x[1], x[2], {"pair" if p else "sale": y[3] for p, y in R if y[0] == v}, {"pair" if p else "sale": y[4] for p, y in R if y[0] == v}) for p_, x in R for v in [x[0]] if not p_}
def _run(j):
    v, name = j; T, N, q, _ = W["VQ"][v]; M = train(T, q, CFGS[name]); return v, name, N, value_(N, q, M), M
def main():
    import time; t0 = time.time(); load(); print(len(F["n"]), "sites,", len(F["s"]), "site and comp pairs, median", int(np.median(F["n"])), f"{time.time()-t0:.0f}s", flush=True); W["VQ"] = build(PRE); print(f"validation models {time.time()-t0:.0f}s", flush=True)
    imp = W["VQ"][2020][3]["sale"]; print("validation model 2020 looks at:", ", ".join(f"{VN[k]} {x:.0f}%" for k, x in sorted(enumerate(imp.get_feature_importance()), key=lambda t: -t[1])[:9]))
    R = {n: np.full(len(F["n"]), np.nan) for n in CFGS}
    with mp.get_context("fork").Pool(13) as p:
        for v, n, N, o, M in p.imap_unordered(_run, [(v, n) for v in PRE for n in CFGS]): R[n][N] = o[:, 0]
    pickle.dump(R, open(K.CACHE / "err" / "chain_pre.pkl", "wb")); d = F["day"]; tu, co = (d >= D(2016, 1, 1)) & (d < MID), (d >= MID) & (d < CUT); print(f"{time.time()-t0:.0f}s\n{'':62s} 2016 to 2018     2019 to 2020")
    for n, e in sorted(R.items(), key=lambda t: mae(t[1][tu | co])): print(f"  {n:60s} {g_(e[tu]):.1f}% {mae(e[tu]):.4f}   {g_(e[co]):.1f}% {mae(e[co]):.4f}")
if __name__ == "__main__": main()
