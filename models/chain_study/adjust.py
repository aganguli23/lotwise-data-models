"""Does the learned adjustment (step 3) earn its place? (2026-12-16) On the locked test, 2016 to 2024, with the similarity weights retrained for every version:
  none      the sales are averaged at their own prices
  fixed     everyone moved by the same share of the fundamentals gap. The share of a year is the one with the lowest error on that copy's own training sales, so it never sees the year it is used on
  learned   as installed: trained together with the weights
Saves .cache/err/adjust.json"""
import json
from prune import *
def train_fixed(T, q, cfg, share):
    """weights retrained around a given share: the share is taken out of the training and put into the prices"""
    keep = F["y"], F["D"]; F["y"] = keep[0] + share * np.clip(keep[1][:, 0], *np.quantile(keep[1][rows(T), 0], [.005, .995])); F["D"] = np.zeros_like(keep[1]); M = train(T, q, cfg); F["y"], F["D"] = keep; return M
def main(spec=None):
    import chain as CH
    ys = list(range(2016, 2025)); S_ = sites(2010, 10 ** 9); d = S_[2]; t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)); cfg = CT.LOCK; C = copies(ys); E = {"learned": run(C, ys)}; G = (0., .25, .5, .6, .7, .85, 1.); kind = cfg["val"][0]
    P = {g: {} for g in G}; own = {g: {} for g in G}
    for c, (_, _, f, VQ, _) in enumerate(C):
        F.clear(); F.update(f)
        for v in ys:
            T, N, q, _ = VQ[v]; lo, hi = np.quantile(F["D"][rows(T), 0], [.005, .995])
            for g in G:
                M = train_fixed(T, q, cfg, g)
                def vals(S):
                    out = {}
                    for a in S:
                        r = np.arange(F["st"][a], F["st"][a] + F["n"][a]); X, _ = design(r, q, cfg); out[a] = (-((X - M["mu"]) / M["sd"]) @ M["w"][F["ar"][a]], g * np.clip(F["D"][r, 0], lo, hi))
                    return out
                for a, x in vals(N).items(): P[g].setdefault(a, []).append(x)
                tr = vals(T); own[g][c, v] = float(np.mean([abs(price(a, [x]) - F["a"][a]) for a, x in tr.items()]))
    F.clear(); F.update(C[0][2]); n = len(d)
    for g in G: E[f"fixed {g:.0%}"] = e = np.full(n, np.nan); [e.__setitem__(a, price(a, p) - F["a"][a]) for a, p in P[g].items()]
    best = {v: min(G, key=lambda g: own[g][0, v] + own[g][1, v]) for v in ys}; e = np.full(n, np.nan)
    for v in ys:
        for a in C[0][3][v][1]: e[a] = E[f"fixed {best[v]:.0%}"][a]
    E["one share a year, chosen on the past"] = e; print("share picked each year:", best); R = {"picked": best}; b = E["learned"]; t &= np.isfinite(b)
    for k, z in E.items():
        g = np.abs(z[t]) - np.abs(b[t]); bt = 100 * g[np.random.default_rng(0).integers(0, len(g), (4000, len(g)))].mean(1); nz = g[np.abs(g) > 1e-12]; R[k] = [100 * float(np.median(np.abs(np.expm1(z[t])))), 100 * float(g.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(nz).pvalue) if len(nz) else 1.]; print(f"  {k:38s} typical miss {R[k][0]:.1f}%  change {R[k][1]:+.2f} [{R[k][2]:+.2f}, {R[k][3]:+.2f}]  p {R[k][4]:.2e}", flush=True)
    json.dump(R, open(K.CACHE / "err" / "adjust.json", "w"), indent=1)
if __name__ == "__main__": main()
