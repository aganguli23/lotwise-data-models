"""Does scaling by the spread of the last 18 months help the model adapt? Research only. Same locked design and 7/1 window.
Every price the model learns from or compares is measured in units of the spread known on that day (sales of the 18 months before, permits already filed), around
that period's median, then turned back into dollars. strength 0 = the installed model, 1 = full scaling, 0.5 = half. `learned` picks the strength for a year by
the errors of the years before it only."""
import test as CT
import chain as CH
from chain import *
from scipy.stats import wilcoxon
REF = .85
def table(day, known, y):
    """(median, spread) of the last 18 months as known on the first day of every 10 day step"""
    out = {}
    for b in range(D(2010, 6, 1) // 10, day.max() // 10 + 1): m = (day < b * 10) & (day >= b * 10 - 548) & (known < b * 10); out[b] = (np.median(y[m]), np.std(y[m], ddof=1)) if m.sum() >= 60 else (np.nan, np.nan)
    return out
def noise_scaled(ids, pair=False, k=30):
    from catboost import CatBoostRegressor
    r = rows(ids); o = np.lexsort((F["X"][r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; pos = np.arange(len(r)) - np.searchsorted(b, b); r = r[pos < k]; e = (F["a"][F["s"][r]] - F["y"][r] - F["D"][r, 0]) * F["f"][r]; w = 1 / np.minimum(F["n"][F["s"][r]], k)
    return CatBoostRegressor(iterations=250, depth=4, learning_rate=.05, l2_leaf_reg=30, loss_function="RMSE", random_seed=0, verbose=0, thread_count=3).fit(seen(r, pair), np.log(np.abs(e) + .05), sample_weight=w)
def main():
    Q, i, day, known, ar = sites(2010, 10 ** 9); kn = np.maximum(A["day"], A["permit"]); tb = table(A["day"], kn, A["y"]); t = np.array([q["t"] for q in Q]); mt, st = np.array([tb.get(x // 10, (np.nan, np.nan)) for x in t]).T; y = np.array([q["a"] for q in Q]); bad = ~np.isfinite(st); mt[bad], st[bad] = np.median(y), REF
    TR = S2.trend_table(list(t)); X0 = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); nd = len(S2.DIRECT); R = {}; CH.noise_fit = noise_scaled
    print("spread known at mid year:", {v: round(float(tb[D(v, 7, 1) // 10][1]), 2) for v in range(2012, 2027)})
    for k in (0., .5, 1.):
        f = (REF / st) ** k; X = X0.copy()
        for c in (nd, nd + 1): X[:, c] = mt + (X[:, c] - mt) * f                              # neighborhood level and the lot's own last sale
        z = mt + (y - mt) * f; h = np.full(len(A["y"]), np.nan)
        def one(v): a, b = learn(v, day, known), (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1)); return b, LEARN["CatBoost"]().fit(X[a], z[a]).predict(X[b])
        for b, p in Parallel(4, prefer="threads")(delayed(one)(v) for v in range(2012, NOW + 1)): h[i[b]] = mt[b] + (p - mt[b]) / f[b]
        F.clear(); F.update(day=day, known=known, ar=ar, i=i, h=h); F.update(flat(Q, i, h)); g = f[F["s"]]; F["f"] = g
        for n in ("price_level_gap", "fundamentals_gap"): F["X"][:, SIM.index(n)] *= g
        F["X"][:, SIM.index("log fundamentals_gap")] = np.log(F["X"][:, SIM.index("fundamentals_gap")] + .1); F["V"][:, :5] *= g[:, None]; m = mt[F["s"]]; F["V"][:, 6] = m + (F["V"][:, 6] - m) * g
        ys = range(2016, NOW + 1); R[k] = CT.errs(ys, build(ys))[0][:, 0]; print("strength", k, "done", flush=True)
    yr = np.searchsorted([D(v, 1, 1) for v in range(2011, 2028)], day, side="right") + 2010; best = np.full(len(day), np.nan); pk = {}
    for v in range(2016, NOW + 1): past = (yr >= 2016) & (yr < v) & (known < D(v, 1, 1) - LEAD); pk[v] = min(R, key=lambda k: mae(R[k][past])) if past.sum() else 0.; best[yr == v] = R[pk[v]][yr == v]
    R["learned"] = best; print("learned strength by year", pk); base = R[0.]; print(f"\n{'':22s}" + "".join(f"{'strength ' + str(k) if k != 'learned' else k:>30s}" for k in R))
    P = [(str(v), yr == v) for v in range(2016, NOW + 1)] + [("2019 to 2021", (yr >= 2019) & (yr <= 2021)), ("calm 2022 to 2024", (yr >= 2022) & (yr <= 2024)), ("TEST 2021 to 2024", (yr >= 2021) & (yr <= 2024)), ("ALL 2017 to 2026", yr >= 2017)] + [("all, " + AREAS[a], (yr >= 2017) & (ar == a)) for a in range(3)]
    for n, m in P:
        s = ""
        for k, e in R.items(): d = np.abs(e[m]) - np.abs(base[m]); d = d[np.isfinite(d) & (np.abs(d) > 1e-12)]; s += f"{g_(e[m]):12.1f}% {mae(e[m]):.4f} " + (f"(p {wilcoxon(d).pvalue:.2f})" if len(d) > 20 else "        ")
        print(f"{n:22s}{s}")
    np.savez(K.CACHE / "err" / "scale.npz", **{str(k): v for k, v in R.items()})
if __name__ == "__main__": main()
