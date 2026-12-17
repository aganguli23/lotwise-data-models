"""A collar around the main model, as a hedge against price shifts (2026-12-14). Uses the yearly out of time values of windows.py (same design, 3, 4, 5, 7, 10 years, no gap).
  core    the installed 7 year model          center  average of the 5 windows (fast ones adapt, slow ones are steady)
  value = center + min(max(core - center, -floor), cap)      applied as one extra adjustment to the core's own 4 to 8 comps
Learned, on the one clock: floor and cap for year v minimise the error of the sales of the 7 years before v that were known 90 days before that January, each valued by
the models of its own year. A light pull toward the center breaks ties. Variants: one width for all, or per area (pulled to the city); collar width also scaled by how much the windows disagree."""
from base import *
import pickle
from scipy.stats import wilcoxon
WIN = (3, 4, 5, 7, 10); GRID = np.r_[0, .02, .04, .06, .08, .1, .125, .15, .2, .3, 9.]; g_ = lambda e: 100 * np.expm1(np.nanmedian(np.abs(e))); mae = lambda e: float(np.nanmean(np.abs(e)))
def main():
    Q, i, day, known, ar = sites(2010, 10 ** 9); Z = pickle.load(open(K.CACHE / "err" / "windows.pkl", "rb")); assert (Z["day"] == day).all(); yr = Z["yr"]; E = np.column_stack([Z["R"][w, 0, 1][0] for w in WIN]); core, cen, dis = E[:, 3], E.mean(1), E.std(1); gap = core - cen
    col = lambda f, c, s=1.: cen + np.clip(gap, -f * s, c * s); G2 = [(f, c) for f in GRID for c in GRID]; ERR = {u: np.column_stack([np.abs(col(f, c, dis / .08 if u else 1.)) for f, c in G2]) for u in (0, 1)}; hub = lambda a: np.where(a < .6, a ** 2, 1.2 * a - .36); pull = np.array([1e-4 * (min(f, .3) + min(c, .3)) for f, c in G2]); R = {"core, 7 years": core, "center, average of 5": cen}; L = {}
    for n, u, by in (("COLLAR", 0, 0), ("collar by area", 0, 1), ("collar, width by disagreement", 1, 0)):
        out = np.full(len(yr), np.nan); H = hub(ERR[u]); L[n] = {}
        for v in range(2017, NOW + 1):
            T = (yr >= max(2016, v - 7)) & (yr < v) & (known < D(v, 1, 1) - LEAD) & np.isfinite(core); city = H[T].mean(0) + pull
            for a in (range(3) if by else [None]): m = (yr == v) & ((ar == a) if by else True); k = T & (ar == a) if by else T; s = (H[k].sum(0) + 300 * H[T].mean(0)) / (k.sum() + 300) + pull if by else city; f, c = G2[int(np.argmin(s))]; out[m] = col(f, c, dis / .08 if u else 1.)[m]; L[n].setdefault(v, []).append((float(f), float(c)))
        R[n] = out
    print("size of core minus center: middle", f"{100*np.expm1(np.nanmedian(np.abs(gap))):.1f}%, top tenth over {100*np.expm1(np.nanquantile(np.abs(gap), .9)):.1f}%"); P = [("2017-26", yr >= 2017), ("2019-21", (yr >= 2019) & (yr <= 2021)), ("TEST 21-24", (yr >= 2021) & (yr <= 2024)), ("2025-26", yr >= 2025)] + [(AREAS[a], (yr >= 2017) & (ar == a)) for a in range(3)]
    w = lambda x, z, m: (lambda d: wilcoxon(d).pvalue if len(d) > 20 else 1)((lambda d: d[np.isfinite(d) & (np.abs(d) > 1e-12)])(np.abs(x[m]) - np.abs(z[m]))); print(f"{'':32s}" + "".join(f"{n:>24s}" for n, _ in P) + "   p against center, 2017-26")
    for n, e in R.items(): print(f"{n:32s}" + "".join(f"{g_(e[m]):7.1f}% {mae(e[m]):.4f} (p{w(e, core, m):.3f})" if n != "core, 7 years" else f"{g_(e[m]):7.1f}% {mae(e[m]):.4f}         " for _, m in P) + (f"   {w(e, cen, yr >= 2017):.2f}" if n[0] in "Cc" and "center" not in n else ""))
    for n in L: print(n, "(floor, cap) in log:", {v: x if len(x) > 1 else x[0] for v, x in L[n].items()})
    a = yr >= 2017; c = R["COLLAR"]; hit = a & (np.abs(c - core) > 1e-9); print("collar moved the core on", f"{hit.sum()/a.sum():.0%} of sales, by {100*np.expm1(np.median(np.abs(c-core)[hit])):.1f}% typically; there core {mae(core[hit]):.4f} collar {mae(c[hit]):.4f}"); print("hindsight only, whole 2017-26, floor/cap -> error:", {x: round(mae(col(x, x)[a]), 4) for x in GRID})
    print("by year, core | center | collar:", {v: tuple(round(g_(x[yr == v]), 1) for x in (core, cen, c)) for v in range(2017, NOW + 1)}); print("width of spread signal: miss of collar when windows agree / middle / disagree", [round(g_(c[a & (dis >= l) & (dis < h)]), 1) for l, h in zip(np.r_[0, np.quantile(dis[a], [1/3, 2/3])], np.r_[np.quantile(dis[a], [1/3, 2/3]), 9])])
if __name__ == "__main__": main()
