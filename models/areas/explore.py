"""How Manhattan, Brooklyn and the other boroughs differ as markets. 2012 to 2020 sales only: nothing from the test years is read."""
import numpy as np
from scipy.stats import rankdata
from base import *
def main():
    Q, i, day, known, ar = sites(2012, CUT); g = lambda x: 100 * np.expm1(np.median(x)); y, la, lo, dy, ls, fa, cl = (A[k] for k in ("y", "lat", "lon", "day", "lbsf", "far", "cls"))
    print(f"{'':52s}" + "".join(f"{a:>17s}" for a in AREAS)); row = lambda n, f: print(f"{n:52s}" + "".join(f"{f(k):>17s}" for k in range(3)))
    row("sites 2012 to 2020", lambda k: str((ar == k).sum())); row("a year", lambda k: f"{(ar == k).sum()/9:.0f}"); pb = np.array([(q["X"][:, 0] <= 1) & (q["X"][:, 1] <= 2) for q in Q], object)
    row("comps within 1 km and 2 years (median)", lambda k: str(int(np.median([m.sum() for m, a in zip(pb, ar) if a == k])))); row("buildable SF (median)", lambda k: f"{np.median(A['bsf'][i[ar == k]]):,.0f}"); row("max FAR, middle half", lambda k: "{:.1f} to {:.1f}".format(*np.quantile(fa[i[ar == k]], [.25, .75])))
    row("spread of log size (sd)", lambda k: f"{ls[i[ar == k]].std():.2f}"); row("spread of log $/BSF (sd)", lambda k: f"{y[i[ar == k]].std():.2f}"); row("price ($ median)", lambda k: f"{np.median(A['price'][i[ar == k]])/1e6:.1f}M"); row("vacant or garage", lambda k: f"{np.isin(cl[i[ar == k]], ['vacant', 'garage']).mean():.0%}"); row("has a building worth valuing", lambda k: f"{np.isfinite(A['asis'][i[ar == k]]).mean():.0%}")
    T = []                                          # price gap between two sales, by distance, for pairs alike in size and density and within 2 years
    for q, a in zip(Q, ar):
        m = (np.abs(q["X"][:, P["size_gap"]]) < .5) & (q["X"][:, P["far_gap"]] < 1) & (q["X"][:, 1] <= 2); T.append(np.column_stack([np.full(m.sum(), a), q["X"][m, 0], np.abs(q["y"][m] - q["a"]), q["X"][m, 1]]))
    T = np.concatenate(T); print("\ntypical price gap between alike sites, by distance")
    for lo_, hi in ((0, .25), (.25, .5), (.5, 1), (1, 2), (2, 3), (3, 5)): row(f"  {lo_} to {hi} km", lambda k: (lambda x: f"{g(x):.0f}%  ({len(x)})" if len(x) > 25 else "-")(T[(T[:, 0] == k) & (T[:, 1] >= lo_) & (T[:, 1] < hi), 2]))
    print("by time apart (within 2 km)"); [row(f"  {a_} to {b_} years", lambda k: (lambda x: f"{g(x):.0f}%")(T[(T[:, 0] == k) & (T[:, 1] < 2) & (T[:, 3] >= a_) & (T[:, 3] < b_), 2])) for a_, b_ in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2))]
    print("\nhow well each gap predicts the price gap (rank correlation inside each site's comps, 3 km and 3 years)"); C = np.full((len(Q), 21), np.nan)
    for a, q in enumerate(Q):
        m = (q["X"][:, 0] <= 3) & (q["X"][:, 1] <= 3)
        if m.sum() < 12: continue
        e = rankdata(np.abs(q["y"][m] - q["a"])); X = np.apply_along_axis(rankdata, 0, q["X"][m]); s = X.std(0); ok = s > 1e-6; C[a, ok] = ((X[:, ok] - X[:, ok].mean(0)) * (e - e.mean())[:, None]).mean(0) / s[ok] / e.std()
    M = np.array([np.nanmean(C[ar == k], 0) for k in range(3)]) * SIGN[:21]; Z = np.array([np.nanmean(C[ar == k], 0) / (np.nanstd(C[ar == k], 0) / np.sqrt(np.isfinite(C[ar == k]).sum(0))) for k in range(3)]) * SIGN[:21]
    for j in np.argsort(-M.mean(0)): row(f"  {GAPS[j]}", lambda k: f"{M[k, j]:+.3f} (t {Z[k, j]:+.0f})")
if __name__ == "__main__": main()
