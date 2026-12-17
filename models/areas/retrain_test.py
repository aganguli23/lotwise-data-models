"""Is the yearly retrain needed? For every year V from 2016 the WHOLE model is frozen as it stood that January (fundamentals trees, which gaps count, their means
and weights, and for the frozen picks each area's recipe) and used on every later year. Comps stay current either way. Compared with the model retrained each January."""
import sys
from rounds import *
def _val(j): a, v, o = j; x = one(a, v, o); return x[0] if x else np.nan
def main():
    setup(range(2016, 2025)); X = np.concatenate([q["X"][:, :21] for q in W["Q"][::5]]); W["ms"] = {n: (X[:, j].mean(), X[:, j].std()) for j, n in enumerate(GAPS[:21])}; Q, i, day, known, ar = (W[k] for k in ("Q", "i", "day", "known", "ar")); h0 = W["H"]["CatBoost"].copy()
    FX = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], W["TR"]) for q in Q], float); y = np.array([q["a"] for q in Q]); V = range(2016, 2025); yr = np.searchsorted([D(k, 1, 1) for k in range(2011, 2026)], day, side="right") + 2010
    s = json.load(open(K.CACHE / "err" / "rounds.json")); keep = [x for x in s["log"] if x[0] in KEEP] if (KEEP := {"down-weight oddly priced comps (mild)", "flatter weights"}) else []; new = {r: dict(BASE) for r in range(3)}
    for n, sc, *_ in keep: new = {r: ({**o, **FIX[n]} if sc in (3, r) else o) for r, o in new.items()}
    models = Parallel(4, prefer="threads")(delayed(lambda v: LEARN["CatBoost"]().fit(FX[learn(v, day, known)], y[learn(v, day, known)]))(v) for v in V)
    for title, opt in (("installed recipe", {r: dict(BASE) for r in range(3)}), ("with the two main fixes", new)):
        E = {}
        for v, m in zip(V, models):
            h = h0.copy(); b = yr >= v; h[i[b]] = m.predict(FX[b]); W["H"]["CatBoost"] = h; ids = np.nonzero(b)[0]; E[v] = np.full(len(day), np.nan)
            with mp.get_context("fork").Pool(13) as p: E[v][ids] = p.map(_val, [(a, v, opt[ar[a]]) for a in ids], chunksize=20)
        W["H"]["CatBoost"] = h0; now = np.full(len(day), np.nan)
        for v in V: now[yr == v] = E[v][yr == v]
        print(f"\n{title.upper()}\nmodel age in years: typical miss and mean log error against this January's model on the same sales, 2016 to 2024")
        for age in range(1, 9):
            o, n = (np.concatenate([x[yr == v + age] for v, x in E.items() if v + age <= 2024]) for x in (None,)) if False else (np.concatenate([E[v][yr == v + age] for v in V if v + age <= 2024]), np.concatenate([now[yr == v + age] for v in V if v + age <= 2024])); d = np.abs(o) - np.abs(n); k = np.abs(d) > 1e-12; print(f"  {age} older: {g_(o):.1f}% {np.nanmean(np.abs(o)):.4f}   retrained {g_(n):.1f}% {np.nanmean(np.abs(n)):.4f}   cost of not retraining {np.nanmean(d):+.4f}, p {wilcoxon(d[k & np.isfinite(d)]).pvalue:.3f}   n {len(d)}")
        t = yr >= 2021; every2 = np.where(np.isin(yr, (2022, 2024)), np.nan, now)
        for v in (2022, 2024): every2[yr == v] = E[v - 1][yr == v]
        print("test 2021 to 2024:"); 
        for n, e in (("retrained every January", now), ("every second January", every2), ("frozen January 2021", E[2021]), ("frozen January 2018", E[2018])):
            d = np.abs(e[t]) - np.abs(now[t]); k = np.abs(d) > 1e-12; print(f"  {n:26s} {g_(e[t]):.1f}% {np.nanmean(np.abs(e[t])):.4f}" + (f"   p {wilcoxon(d[k]).pvalue:.2f}" if k.any() else "        ") + "   by year " + " ".join(f"{g_(e[yr == u]):.1f}%" for u in range(2021, 2025)) + "   by area " + " ".join(f"{g_(e[t & (ar == r)]):.1f}%" for r in range(3)))
if __name__ == "__main__": main()
