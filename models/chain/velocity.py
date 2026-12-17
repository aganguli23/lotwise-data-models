"""Recency bias driven by how fast a borough's prices are moving (2026-12-14, research). Same design, 7/1 window, real time.
For borough b on day t, from site sales of the 2 years before whose permit was filed by then: m = price change per year (log, within neighborhoods), se = its standard error.
  velocity = sqrt(m^2 + se^2)   movement and thin data both raise it      |shrunk m| = movement only, after discounting noise
Places:  comps     a learned extra penalty on comp age x velocity (zero or more, trained with all other weights)
         training  a sale's weight halves every H years, H = H0 / (velocity / its usual level)
         drift     each comp moves by a learned share of shrunk m x its age (the market conditions adjustment of an appraisal)"""
import test as CT
from chain import *
from scipy.stats import wilcoxon
from catboost import CatBoostRegressor
def table(ts):
    """{(borough, month): (m, se, shrunk m)}"""
    out = {}; nta = np.unique(A["nta"], return_inverse=True)[1]
    for b in np.unique(A["boro"]):
        for mo in sorted({t // 30 for t in ts}):
            d = mo * 30; s = np.nonzero((A["boro"] == b) & (A["day"] < d) & (A["day"] >= d - 730) & (A["permit"] < d))[0]; out[b, mo] = (0., .35, 0.)
            if len(s) < 12: continue
            g, n = nta[s], np.bincount(nta[s]); dm = lambda v: v - (np.bincount(g, v) / np.maximum(n, 1))[g]; x, y = dm(A["day"][s] / 365.25), dm(A["y"][s]); sxx, df = x @ x, len(s) - (n > 0).sum() - 1
            if sxx < .5 or df < 5: continue
            m = x @ y / sxx; se = np.sqrt(((y - m * x) ** 2).sum() / df / sxx); out[b, mo] = (np.clip(m, -.6, .6), min(se, .35), m * .0064 / (.0064 + se ** 2))
    return out
RUN = {"none": {}, "comps: velocity": {"sim": "v"}, "comps: movement only": {"sim": "m"}, "drift adjustment": {"drift": 1}, "training: velocity, H0 6": {"H": 6, "by": "v"}, "training: velocity, H0 3": {"H": 3, "by": "v"}, "training: movement, H0 6": {"H": 6, "by": "m"}, "training: flat, half per 4 yrs": {"H": 4, "by": None}, "comps + training velocity": {"sim": "v", "H": 6, "by": "v"}, "all three": {"sim": "v", "drift": 1, "H": 6, "by": "v"}}
def run(n):
    c = RUN[n]; Q, i, day, known, ar, X, y, V, TB = (G[k] for k in ("Q", "i", "day", "known", "ar", "X", "y", "V", "TB")); bo = A["boro"][i]; F.clear(); F.update(day=day, known=known, ar=ar, i=i); cur = {}
    def rec(ids):
        mo = (D(cur["v"], 1, 1)) // 30; w = np.ones(len(ids)); age = (D(cur["v"], 1, 1) - day[ids]) / 365.25
        for b in np.unique(bo[ids]):
            m, se, sh = TB[b, mo]; r = {"v": np.hypot(m, se) / G["typ"][0], "m": abs(sh) / G["typ"][1], None: 1.}[c["by"]]; k = bo[ids] == b; w[k] = .5 ** (age[k] * np.clip(r, .25, 4) / c["H"]); w[k] /= w[k].mean()
        return w
    h = np.full(len(A["y"]), np.nan); F["rec"] = rec if "H" in c else None
    for v in range(2012, NOW + 1): cur["v"] = v; t, b = np.nonzero(learn(v, day, known))[0], (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1)); w = recency(t); h[i[b]] = np.mean([CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=2).fit(X[t], y[t], sample_weight=w).predict(X[b]) for k in range(3)], 0)
    F.update(h=h); F.update(flat(Q, i, h)); s = F["s"]; age = F["X"][:, SIM.index("years_before")]
    cfg = {**CT.LOCK, "adj": "drift" if c.get("drift") else "fund"}
    if c.get("drift"): F["D"] = np.column_stack([F["D"], V[s, 2] * age])
    if c.get("sim"): F["X"] = np.column_stack([F["X"], age * (np.hypot(V[s, 0], V[s, 1]) if c["sim"] == "v" else np.abs(V[s, 2]))])
    e = np.full(len(day), np.nan); info = {}
    for v in range(2016, NOW + 1):
        cur["v"] = v; _, T, N, q, m = validation(v, True); M = train(T, {"pair": q}, cfg); e[N] = value_(N, {"pair": q}, M)[:, 0]; w = M["w"].mean(0)
        info[v] = (round(float(w[len(SIM)]), 2) if c.get("sim") else None, np.round(M["adj"][:, 1] / M["ds"][1], 2).tolist() if c.get("drift") else None)
    return n, e, info
def main():
    global G
    Q, i, day, known, ar = sites(2010, 10 ** 9); t = np.array([q["t"] for q in Q]); bo = A["boro"][i]; TB = table(list(t) + [D(v, 1, 1) for v in range(2012, NOW + 1)]); V = np.array([TB[b, x // 30] for b, x in zip(bo, t)]); TR = S2.trend_table(list(t)); early = day < D(2016, 1, 1)
    G = dict(Q=Q, i=i, day=day, known=known, ar=ar, V=V, TB=TB, typ=(np.median(np.hypot(V[early, 0], V[early, 1])), np.median(np.abs(V[early, 2]))), X=np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float), y=np.array([q["a"] for q in Q])); R = {}; W["I"] = {}
    yr = np.searchsorted([D(v, 1, 1) for v in range(2011, 2028)], day, side="right") + 2010; print("usual velocity before 2016", np.round(G["typ"], 3), "\nas known mid year: price change a year / velocity"); [print(f"  {b:14s}" + " ".join(f"{str(v)[2:]}:{TB2[0]:+.2f}/{np.hypot(*TB2[:2]):.2f}" for v in range(2014, 2027) for TB2 in [np.median(V[(bo == b) & (yr == v)], 0)] if ((bo == b) & (yr == v)).any())) for b in ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")]
    f = K.CACHE / "err" / "velocity.pkl"; R = {}
    with mp.get_context("fork").Pool(6) as p:
        for n, e, z in p.imap_unordered(run, RUN, chunksize=1): R[n] = e; W["I"][n] = z; pickle.dump(dict(R=R, I=W["I"], yr=yr, bo=bo), open(f, "wb")); print("done", n, flush=True)
    vel = np.hypot(V[:, 0], V[:, 1]); al = yr >= 2017; fast = al & (vel > np.quantile(vel[al], .67)); P = [("2017-26", al), ("2019-21", (yr >= 2019) & (yr <= 2021)), ("TEST 21-24", (yr >= 2021) & (yr <= 2024)), ("fast third", fast), ("other two", al & ~fast), ("Manhattan", al & (bo == "Manhattan")), ("2016-20", (yr >= 2016) & (yr <= 2020))]; base = R["none"]; print(f"\n{'':30s}" + "".join(f"{n + ' ' + str(m.sum()):>24s}" for n, m in P))
    for n in RUN:
        s = ""
        for _, m in P: d = np.abs(R[n][m]) - np.abs(base[m]); d = d[np.isfinite(d) & (np.abs(d) > 1e-12)]; s += f"{g_(R[n][m]):8.1f}% {mae(R[n][m]):.4f}" + (f" (p{wilcoxon(d).pvalue:.2f})" if len(d) > 20 else "        ")
        print(f"{n:30s}{s}")
    for n in ("comps: velocity", "comps: movement only", "drift adjustment", "all three"): print(n, "learned:", W["I"][n])
if __name__ == "__main__": main()
