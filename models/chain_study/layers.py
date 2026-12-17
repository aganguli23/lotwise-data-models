"""What every layer of the land value model is worth (2026-12-16), on the full rolling test: 2016 to 2024, each year valued by models that only knew earlier sales.

  remove one     the installed model with one layer taken out and everything after it retrained
  add one        from 5 random nearby sales up to the installed model, one layer at a time (the order matters)
  fair split     similarity, evidence and adjustment can each be on or off: all 8 combinations, every one retrained, and the gain over the 8 closest sales shared out by the average of what a
                 layer adds in every possible order (Shapley)
p: paired Wilcoxon on the size of each sale's miss, also after a Holm correction for the number of tests. 95% range: 4,000 resamples of the sales. Saves .cache/err/layers.json"""
import json
from itertools import combinations
from math import factorial
from scipy.optimize import minimize_scalar
from design import *
from split import simple_rules, REC_YEARS
import split as SP

def near(a):
    """the 8 closest sales of a site, no more than 5 km and the last 2 or 3 years (the simple rule). Falls back to all"""
    r = np.arange(F["st"][a], F["st"][a] + F["n"][a]); X = F["X"][r]; m = (X[:, 0] <= 5) & (X[:, 1] <= REC_YEARS[F["ar"][a]]); m = m if m.sum() >= 4 else np.ones(len(r), bool); r = r[m]; return r[np.argsort(X[m, 0], kind="stable")[:8]]
def closest(C, ys, adjust):
    """equal weights on the 8 closest, with or without a learned share of the fundamentals gap (one per area and copy, learned on the copy's own window)"""
    n = len(C[0][2]["n"]); e = np.full(n, np.nan); out = []
    for _, _, f, VQ, _ in C:
        F.clear(); F.update(f); nb = {}; y_, g_2 = np.full(n, np.nan), np.full(n, np.nan)
        for a in np.nonzero(F["n"] >= 4)[0]: r = near(a); y_[a], g_2[a] = F["y"][r].mean(), np.clip(F["D"][r, 0], -1.5, 1.5).mean()
        p = np.full(n, np.nan)
        for v in ys:
            T, N, _, _ = VQ[v]
            for k in range(3):
                Tk, Nk = T[F["ar"][T] == k], N[F["ar"][N] == k]; s = 0.
                if adjust: h = lambda b: np.nanmean(np.abs(y_[Tk] + b * g_2[Tk] - F["a"][Tk])); s = minimize_scalar(h, bounds=(0, 1.2), method="bounded").x
                p[Nk] = y_[Nk] + s * g_2[Nk]
        out.append(p)
    return np.mean(out, 0) - C[0][2]["a"]
def blind(C, ys):
    """no fundamentals anywhere: not in the evidence, the similarity or the adjustment. Both steps after it retrained"""
    out = []
    for w, R, f, VQ, Ms in C:
        F.clear(); F.update({**f, "X": f["X"].copy(), "V": f["V"].copy(), "D": f["D"].copy()}); F["X"][:, [SIM.index(k) for k in SIM if "fundamentals" in k]] = 0; F["V"][:, 0] = np.nan; F["D"][:, 0] = 0; CH.WINDOW = w; Q2 = build(ys); out.append((w, R, dict(F), Q2, {v: train(Q2[v][0], Q2[v][2], L) for v in ys}))
    return run(out, ys)
def main():
    ys = range(2016, 2025); C = copies(ys); d, ar = C[0][2]["day"], C[0][2]["ar"]; E = {}
    off = lambda M: {**M, "adj": M["adj"] * 0}; E["installed"] = run(C, ys); none = {**L, "val": ()}
    E["SEA"] = E["installed"]; E["SA"] = run(C, ys, none); E["EA"] = run(C, ys, {**L}, flatX=True); E["A"] = closest(C, ys, True); E[""] = closest(C, ys, False)
    keep = [c[2]["D"] for c in C]                                              # adjustment off and the weights retrained without it
    for c in C: c[2]["D"] = np.zeros_like(c[2]["D"])
    E["SE"] = run(C, ys, {**L}); E["S"] = run(C, ys, none); E["E"] = run(C, ys, {**L}, flatX=True)
    for c, D_ in zip(C, keep): c[2]["D"] = D_
    E["no fundamentals"] = blind(C, ys); E["equal weights"] = run(C, ys, equal=True); E["one city model"] = run(C, ys, {**L, "area": np.inf}); E["3.5 years only"] = run(C[:1], ys); E["10.5 years only"] = run(C[1:], ys)
    S2.SEEDS = 30; E["30 models in step 1"] = run(copies(ys), ys); S2.SEEDS = 3
    Q, i, day, known, ar_ = sites(2010); SP.F0 = dict(day=day, known=known, ar=ar_, i=i); t2 = day >= D(2016, 1, 1); r5, _ = simple_rules(Q, i, t2); at = {int(x): k for k, x in enumerate(i)}; ids = C[0][1]["i"]; rnd = np.full((len(d), 50), np.nan)
    for a, x in enumerate(ids):
        if int(x) in at: rnd[a] = r5[at[int(x)]]
    t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)); t &= np.all([np.isfinite(e) for k, e in E.items()], 0) & np.isfinite(rnd).all(1); B = np.abs(E["installed"][t]); ape = lambda e: 100 * float(np.median(np.abs(np.expm1(e)))); ix = np.random.default_rng(0).integers(0, t.sum(), (4000, t.sum())); R = {"sales": int(t.sum())}; print(t.sum(), "sales valued by every version")
    def cmp(worse, better):
        x = np.abs(worse[t]) - np.abs(better[t]) if worse.ndim == 1 else np.abs(worse[t]).mean(1) - np.abs(better[t]); z = x[np.abs(x) > 1e-12]; m = x[ix].mean(1); return 100 * x.mean(), *(100 * np.quantile(m, [.025, .975])), float(wilcoxon(z).pvalue)
    print("\nREMOVE ONE: typical miss, added mean log error (x100), 95% range, p"); rm = [("Step 1, fundamentals (everywhere)", "no fundamentals"), ("Step 1, 30 models instead of 3 (not removed)", "30 models in step 1"), ("Step 2, evidence", "SA"), ("Step 3, adjustment", "SE"), ("Step 4, similarity", "EA"), ("Step 5, learned weights (equal instead)", "equal weights"), ("Area differences", "one city model"), ("Short memory copy", "10.5 years only"), ("Long memory copy", "3.5 years only")]
    rows_ = [(n, ape(E[k][t]), *cmp(E[k], E["installed"])) for n, k in rm]; ps = np.array([r[-1] for r in rows_]); order = np.argsort(ps); holm = np.empty(len(ps)); mx = 0
    for q, j in enumerate(order): mx = max(mx, min(1, ps[j] * (len(ps) - q))); holm[j] = mx
    print(f"  {'installed':44s} {ape(E['installed'][t]):.1f}%   mean log error {100*B.mean():.2f}")
    R["remove"] = [(*r, float(h)) for r, h in zip(rows_, holm)]
    for r in R["remove"]: print(f"  {r[0]:44s} {r[1]:.1f}%   {r[2]:+.2f}  [{r[3]:+.2f}, {r[4]:+.2f}]  p {r[5]:.1e}  corrected {r[6]:.1e}")
    print("\nADD ONE"); ladder = [("5 random nearby sales", rnd), ("8 closest sales, equal weights", E[""]), ("+ learned similarity weights", E["S"]), ("+ evidence", E["SE"]), ("+ adjustment = installed", E["installed"])]; R["add"] = []
    for k, (n, e) in enumerate(ladder):
        m = np.mean([ape(e[t][:, j]) for j in range(50)]) if e.ndim == 2 else ape(e[t]); c = cmp(ladder[k - 1][1], e) if k else (0, 0, 0, 1); R["add"].append((n, m, *c)); print(f"  {n:34s} {m:.1f}%   gain {c[0]:+.2f}  [{c[1]:+.2f}, {c[2]:+.2f}]  p {c[3]:.1e}")
    print("\nFAIR SPLIT of the gain over the 8 closest sales"); err = {frozenset(k): np.abs(E[k][t]) for k in ("", "S", "E", "A", "SE", "SA", "EA", "SEA")}; tot = err[frozenset()] - err[frozenset("SEA")]; R["combos"] = {"".join(sorted(k)) or "none": [round(ape(E["".join(c for c in "SEA" if c in k)][t]), 2), round(100 * float(x.mean()), 2)] for k, x in err.items()}; print("  combinations", R["combos"]); R["split"] = []
    for p, n in (("S", "similarity"), ("E", "evidence"), ("A", "adjustment")):
        z = 0
        for m in range(3):
            for s in combinations([q for q in "SEA" if q != p], m): z = z + factorial(m) * factorial(2 - m) / 6 * (err[frozenset(s)] - err[frozenset((*s, p))])
        sh = z[ix].mean(1) / tot[ix].mean(1); R["split"].append((n, 100 * float(z.mean()), float(z.mean() / tot.mean()), *map(float, np.quantile(sh, [.025, .975])), float(wilcoxon(z).pvalue))); r = R["split"][-1]; print(f"  {n:12s} {r[1]:+.2f}  {r[2]:.0%} of the gain  [{r[3]:.0%}, {r[4]:.0%}]  p {r[5]:.1e}")
    print("by area, installed against without each step (typical miss)"); R["areas"] = {}
    for k, n in enumerate(AREAS): m = t & (ar == k); R["areas"][n] = {"n": int(m.sum()), **{q: round(ape(E[q][m]), 1) for q in ("installed", "SA", "SE", "EA", "no fundamentals")}}; print("  ", n, R["areas"][n])
    json.dump(R, open(K.CACHE / "err" / "layers.json", "w"), indent=1); np.savez(K.CACHE / "err" / "layers.npz", t=t, **{k or "none": v for k, v in E.items()})
if __name__ == "__main__": main()
