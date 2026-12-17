"""The installed model: two copies of the learned chain averaged 50/50, one with a short memory (3.5 years) and one with a long one (10.5 years), no gap (2026-12-14).
Each copy has its own fundamentals, validation, similarity and adjustment, trained on its own window. They are averaged BEFORE comps are picked: a sale's score (log weight) is
the mean of its two scores, its adjustment the mean of its two adjustments. Then one list is picked: the best 4, up to 8 while a sale earns 10% of the best one's weight.
The value is the weighted average of exactly those adjusted sales. Nothing else is added.
Test: the full rolling period, 2017 to today, every year valued by models that only knew earlier sales."""
import test as CT
import chain as CH
from chain import *
from scipy.stats import wilcoxon
WINDOWS = (3.5, 10.5)
def scores_(a, q, M):
    """(score, adjustment) by one copy of every sale that may be a comp of site a"""
    r = np.arange(F["st"][a], F["st"][a] + F["n"][a]); X, Dd = design(r, q, M["cfg"]); k = F["ar"][a]; return -((X - M["mu"]) / M["sd"]) @ M["w"][k], (np.clip(Dd, M["lo"], M["hi"]) / M["ds"]) @ M["adj"][k], np.abs(Dd[:, 0])
def one(a, parts):
    """log value, spread of the comps, how much they differ, disagreement of the copies on these comps, comps used"""
    s, ad, g = (np.mean([p[j] for p in parts], 0) for j in range(3)); o, w = weigh(s, None); y = F["y"][F["st"][a]:F["st"][a] + F["n"][a]]; v = y[o] + ad[o]; p = float(w @ v); u = []
    for x in parts: z = np.exp(x[0][o] - x[0][o].max()); u.append(float(z @ (y[o] + x[1][o]) / z.sum()))
    return p, float(np.sqrt(w @ (v - p) ** 2)), float(w @ g[o]), max(u) - min(u), len(o)
def copies(ys):
    """trains both copies for every year in ys: [(window, R, F, years, models)]"""
    Q, i, day, known, ar = sites(2010, 10 ** 9); out = []
    for w in WINDOWS:
        CH.WINDOW = w; h, m, X = fundamentals(Q, i, day, known); F.clear(); F.update(day=day, known=known, ar=ar, i=i, h=h); F.update(flat(Q, i, h)); VQ = build(ys); Ms = {v: train(VQ[v][0], VQ[v][2], CT.LOCK) for v in ys}; out.append((w, dict(Q=Q, i=i, day=day, known=known, ar=ar, h=h, M=m, X=X, by_year=dict(CH.BY_YEAR)), dict(F), VQ, Ms))
    return out
def value(C, ys):
    """array per site: error, spread, differ, disagreement, comps used"""
    n = len(C[0][2]["n"]); E = np.full((n, 5), np.nan)
    for v in ys:
        P = []
        for _, _, f, VQ, Ms in C: F.clear(); F.update(f); P.append({a: scores_(a, VQ[v][2], Ms[v]) for a in VQ[v][1]})
        for a in C[0][3][v][1]: o = one(a, [p[a] for p in P]); E[a] = (o[0] - F["a"][a], *o[1:])
    return E
def main():
    ys = range(2016, NOW + 1); C = copies(ys); E = value(C, ys); d, ar = F["day"], F["ar"]; yr = np.searchsorted([D(v, 1, 1) for v in range(2011, 2028)], d, side="right") + 2010; al = yr >= 2017; e = E[:, 0]; seven = np.load(K.CACHE / "err" / "chain_err.npy"); Z = pickle.load(open(K.CACHE / "err" / "windows.pkl", "rb"))["R"]; old = np.load(K.CACHE / "err" / "blend_4_10.npy")[:, 0]; R = {"BLEND 3.5 + 10.5": e, **{f"{c[0]} years alone": value([c], ys)[:, 0] for c in C}, "4 + 10 with shared adjustment": old, "7 years": seven, "3 + 10 average": (Z[3, 0, 1][0] + Z[10, 0, 1][0]) / 2, "5 model average": np.mean([Z[w, 0, 1][0] for w in (3, 4, 5, 7, 10)], 0)}
    p = lambda x, z, m: wilcoxon((lambda q: q[np.isfinite(q)])(np.abs(x[m]) - np.abs(z[m]))).pvalue; print(f"{'full rolling test, 2017 to 2026':34s} n {al.sum()}")
    for n, x in R.items(): print(f"  {n:30s} {g_(x[al]):.1f}% {mae(x[al]):.4f}" + (f"  blend against it p {p(e, x, al):.3f}" if x is not e else "") + "   areas " + " ".join(f"{g_(x[al & (ar == k)]):.1f}%" for k in range(3)) + f"   around the shift {g_(x[(yr >= 2019) & (yr <= 2021)]):.1f}%   lean {100*np.expm1(np.nanmedian(x[al])):+.1f}%   within 25% {np.mean(np.abs(np.expm1(x[al])) < .25):.0%}")
    print("by year", {v: (round(float(g_(e[yr == v])), 1), int((yr == v).sum())) for v in ys}); print("comps used", round(float(E[al, 4].mean()), 1), "min, max", E[al, 4].min(), E[al, 4].max(), "| miss when the copies agree, middle, disagree", [round(float(g_(e[al & (E[:, 3] >= l) & (E[:, 3] < h)])), 1) for l, h in zip(np.r_[0, np.quantile(E[al, 3], [1/3, 2/3])], np.r_[np.quantile(E[al, 3], [1/3, 2/3]), 99])]); np.save(K.CACHE / "err" / "blend.npy", E)
if __name__ == "__main__": main()
