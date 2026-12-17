"""Which training window? Fixed 80/20 against rolling windows of a constant length (2026-12-14). Same locked design everywhere; every part, fundamentals
included, learns only from the window. Nothing here changes what is installed.
  fixed      train on 2010 to 2020 (80%), never retrained, test on 2021 to 2024 (20%)
  rolling W  the model used in year v learns from W years of sales, always W. Gap: the last year before v is left out, its permits are still coming in
  expanding  every sale since 2010, for reference (what is installed)
Windows that would start before 2010 use what there is, so 10 years is only truly 10 from 2020 (no gap) or 2021 (gap) on.
Judged on more than accuracy: lean, steadiness over the years, how much values jump at a retrain, how many Manhattan sales a model learns from."""
import test as CT
from chain import *
from scipy.stats import wilcoxon
W80 = ("fixed", 0, 99); COMBO = [W80, (None, 1, 1)] + [(w, g, 1) for g in (1, 0) for w in (10, 7, 5, 4, 3)] + [(w, g, 2) for g in (1, 0) for w in (10, 7, 5)]
name = lambda c: "FIXED 80/20 (2010 to 2020)" if c == W80 else f"{'expanding since 2010' if c[0] is None else f'rolling {c[0]} years'}, {'gap' if c[1] else 'no gap'}, every {'year' if c[2] == 1 else '2nd year'}"
LAST = 2026

def learned(c, u):
    day, known = G["day"], G["known"]; m = (known < D(u, 1, 1) - LEAD) & (day < D(u - c[1], 1, 1)); return m if c[0] in (None, "fixed") else m & (day >= D(u - c[1] - c[0], 1, 1))
def model_year(c, v):
    if c == W80: return min(v, 2021)
    return v if c[2] == 1 or v < 2017 else v - (v - 2017) % 2           # every second year: 2017, 2019, 2021 (so the test starts on a fresh model), 2023, 2025
def fund(m):
    from catboost import CatBoostRegressor
    m = np.frombuffer(m, bool); return np.mean([CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=2).fit(G["FX"][m], G["y"][m]).predict(G["FX"]) for k in range(3)], 0)

def run(c):
    Q, i, day = G["Q"], G["i"], G["day"]; yr = G["yr"]; h = np.full(len(A["y"]), np.nan)
    for v in range(2012, LAST + 1):
        m = learned(c, model_year(c, v)); b = yr == v
        if m.sum() >= 100: h[i[b]] = G["fund"][m.tobytes()][b]
    F.clear(); F.update(day=day, known=G["known"], ar=G["ar"], i=i, h=h); F.update(flat(Q, i, h)); ok = np.isfinite(h[i]) & (F["n"] >= 4); e = np.full(len(day), np.nan); done, info = {}, {}
    def price(v, u, N):
        m, M = done[u]; q = np.full(len(F["s"]), np.nan); r = rows(N); q[r] = m.predict(seen(r, True)); return value_(N, {"pair": q}, M)[:, 0]
    for v in range(2016, LAST + 1):
        u = model_year(c, v); T = np.nonzero(ok & learned(c, u))[0]; N = np.nonzero((F["n"] >= 4) & (yr == v))[0]
        if u not in done:
            q = np.full(len(F["s"]), np.nan)
            for b in np.array_split(T, 4): r = rows(b); q[r] = noise_fit(np.setdiff1d(T, b), True).predict(seen(r, True))
            done[u] = noise_fit(T, True), train(T, {"pair": q}, CT.LOCK)
        e[N] = price(v, u, N); info[v] = (len(T), int((F["ar"][T] == 0).sum()))
    jump = np.full((len(day)), np.nan)                                     # the same site on the same day, valued by this model and by the one before it
    for v in range(2021, LAST + 1):
        u, p = model_year(c, v), model_year(c, v - 1)
        if u == p: continue
        N = np.nonzero((F["n"] >= 4) & (yr == v))[0]; hs = h[i].copy(); hs[N] = G["fund"][learned(c, p).tobytes()][N]; keep = {k: F[k] for k in ("X", "D", "V")}; F.update(flat(Q, i, h, hs)); jump[N] = price(v, p, N) - e[N]; F.update(keep)
    return c, e, info, jump

def main():
    global G
    f = K.CACHE / "err" / "windows.pkl"; R = pickle.load(open(f, "rb"))["R"] if "add" in sys.argv else {}; todo = [c for c in COMBO if c not in R]      # add: only windows not run yet
    Q, i, day, known, ar = sites(2010, 10 ** 9); TR = S2.trend_table([q["t"] for q in Q]); yr = np.searchsorted([D(k, 1, 1) for k in range(2011, 2028)], day, side="right") + 2010
    G = dict(Q=Q, i=i, day=day, known=known, ar=ar, yr=yr, FX=np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float), y=np.array([q["a"] for q in Q])); ms = sorted({m.tobytes() for c in todo for v in range(2012, LAST + 1) for m in [learned(c, model_year(c, v))] if m.sum() >= 100}); print(len(ms), "fundamentals models", flush=True)
    with mp.get_context("fork").Pool(7) as p: G["fund"] = dict(zip(ms, p.map(fund, ms, chunksize=1)))
    print("trained", flush=True)
    with mp.get_context("fork").Pool(5) as p:
        for c, *x in p.imap_unordered(run, todo, chunksize=1): R[c] = x; print("done", name(c), flush=True)
    pickle.dump(dict(R=R, day=day, ar=ar, yr=yr), open(f, "wb")); report(R, yr, ar); folds(R, yr, ar)

def report(R, yr, ar):
    P = {"2016-20": (yr >= 2016) & (yr <= 2020), "TEST 2021-24": (yr >= 2021) & (yr <= 2024), "2025-26": yr >= 2025}; te = P["TEST 2021-24"]; ref = np.abs(R[10, 1, 1][0])
    print(f"\ntypical miss, mean log error, p against rolling 10 with gap\n{'':42s}" + "".join(f"{k:>28s}" for k in P))
    for c in COMBO:
        e = R[c][0]; s = ""
        for m in P.values(): d = np.abs(e[m]) - ref[m]; d = d[np.isfinite(d) & (np.abs(d) > 1e-9)]; s += f"   {g_(e[m]):5.1f}% {mae(e[m]):.4f} " + (f"(p {wilcoxon(d).pvalue:.3f})" if len(d) > 20 else "(same)   ")
        print(f"  {name(c):40s}{s}")
    print(f"\nsteadiness, test years\n{'':42s} miss by year 2021 to 2026                 worst-best   lean by area MN, BK, other   average lean   within 25%   off by 2x+   jump at a retrain   sales learned from (Manhattan) 2021, 2024")
    for c in COMBO:
        e, n, j = R[c]; y = [g_(e[yr == v]) for v in range(2021, 2027)]; ab = np.abs(e[te]); print(f"  {name(c):40s} " + " ".join(f"{x:5.1f}" for x in y) + f"   {max(y[:4])-min(y[:4]):5.1f}      " + " ".join(f"{100*np.expm1(np.nanmedian(e[te & (ar == k)])):+5.0f}%" for k in range(3)) + f"     {100*np.expm1(np.nanmedian(e[te])):+5.1f}%       {np.mean(np.expm1(ab) < .25):.0%}         {np.mean(ab > np.log(2)):.1%}       {100*np.expm1(np.nanmedian(np.abs(j))) if np.isfinite(j).any() else 0:5.1f}%        {n[2021][0]} ({n[2021][1]}), {n[2024][0]} ({n[2024][1]})")
    print("\nmean log error by area, test"); [print(f"  {name(c):40s} " + "  ".join(f"{g_(R[c][0][te & (ar == k)]):.1f}% {mae(R[c][0][te & (ar == k)]):.4f}" for k in range(3))) for c in COMBO]
def folds(R, yr, ar, pick=((4, 0, 1), (4, 1, 1), (5, 0, 1), (5, 1, 1), (7, 1, 1), (10, 1, 1), (None, 1, 1))):
    """every test year from 2016, where 4 and 5 year windows are already full length (5 years with the gap learns from 2010 to 2014 for 2016)"""
    a = (yr >= 2016) & (yr <= 2024); print("\nEVERY TEST YEAR, typical miss 2016 to 2024 | all 9 years: miss, mean log error, within 25%, lean, sd of yearly miss | p in mean error terms against 5/1 gap and 4/1 gap")
    w = lambda x, z, m: (lambda d: wilcoxon(d[np.isfinite(d) & (np.abs(d) > 1e-9)]).pvalue if (np.abs(d) > 1e-9).sum() > 20 else 1)(np.abs(x[m]) - np.abs(z[m]))
    for c in pick: e = R[c][0]; y = [g_(e[yr == v]) for v in range(2016, 2025)]; print(f"  {name(c):38s} " + " ".join(f"{x:5.1f}" for x in y) + f" | {g_(e[a]):.1f}% {mae(e[a]):.4f}  {np.mean(np.expm1(np.abs(e[a])) < .25):.0%}  {100*np.expm1(np.nanmedian(e[a])):+.1f}%  {np.std(y):.1f} | {w(e, R[5, 1, 1][0], a):.3f} {w(e, R[4, 1, 1][0], a):.3f} | areas " + "  ".join(f"{g_(e[a & (ar == k)]):.1f}% {mae(e[a & (ar == k)]):.4f}" for k in range(3)) + f" | sales in the model, smallest {min(R[c][1][v][0] for v in range(2016, 2025))}, Manhattan {min(R[c][1][v][1] for v in range(2016, 2025))}")
if __name__ == "__main__": main()
