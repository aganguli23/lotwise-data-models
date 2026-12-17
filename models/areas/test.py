"""The test, 2021 to 2024. Frozen on pretest.py before this was first run: KAPPA 0 (each area picks its own grid every January from its own past errors).
That row is the result. Every other row is a comparison and is never a reason to switch."""
import pickle
import numpy as np
from scipy.stats import wilcoxon
from walk import *
KAPPA = 0
def main():
    Z = pickle.load(open(OUT, "rb")); E, i, day, known, ar = (Z[k] for k in ("E", "i", "day", "known", "ar")); Y = range(2021, YEARS[-1] + 1); t = day >= CUT
    main_, log = play(E, day, known, ar, Y, KAPPA); one, log1 = play(E, day, known, ar, Y, 10 ** 9); R = {"area models, picked yearly (the result)": main_, "one city model, picked yearly": one}
    frozen = pick(E, ar, learn(2021, day, known) & (day >= FROM), KAPPA); f = np.full(len(day), np.nan)
    for k in range(3): f[ar == k] = E[ar == k, frozen[k]]
    R["area models, picks frozen at 2021"] = f
    for kd in KIND: col = [j for j, c in enumerate(CONF) if c[0] == kd]; EE = np.full_like(E, np.nan); EE[:, col] = E[:, col]; R[f"  only {kd}"] = play(EE, day, known, ar, Y, KAPPA)[0]
    R["previous settings (city, 50%, 3 km, 2 yrs)"] = E[:, CONF.index(("city", .5, 3., 2, 0))]
    Q, *_ = sites(2010 if LIVE else 2011); rng = np.random.default_rng(0); r = np.full((len(day), 50), np.nan)
    for a in np.nonzero(t)[0]:
        y = Q[a]["y"][pool(Q[a], 3., 2)]
        if len(y) >= 4: r[a] = [rng.choice(y, min(5, len(y)), replace=False).mean() - Q[a]["a"] for _ in range(50)]
    R["5 random nearby comps"] = r
    T = t & np.isfinite(main_) & np.isfinite(r[:, 0]); g = lambda e: 100 * np.expm1(np.median(np.abs(e))); G = [T] + [T & (ar == k) for k in range(3)]; print("test sites", t.sum(), "priced", T.sum(), [int(x.sum()) for x in G[1:]])
    print(f"{'typical miss (p against the result)':46s}{'all':>15s}" + "".join(f"{a:>17s}" for a in AREAS))
    for n, e in R.items():
        def cell(x):
            a, b = np.abs(e[x]), np.abs(main_[x]); a = a if a.ndim == 1 else a.mean(1); o = np.isfinite(a + b); d = a[o] - b[o]; gg = np.mean([g(e[x][:, j]) for j in range(50)]) if e.ndim == 2 else g(e[x][o]); return f"{gg:.1f}%" + (f" ({wilcoxon(d).pvalue:.2f})" if (np.abs(d) > 1e-12).any() else " (-)")
        print(f"{n:46s}" + "".join(f"{cell(x):>16s} " for x in G))
    e = main_; print("\nby year", {v: f"{g(e[T & (day >= D(v,1,1)) & (day < D(v+1,1,1))]):.1f}%" for v in Y}, "| within 25%:", f"{(np.abs(np.expm1(e[T]))<.25).mean():.0%}", "| median over or under:", f"{100*np.expm1(np.median(e[T])):+.1f}%", [f"{100*np.expm1(np.median(e[x])):+.1f}%" for x in G[1:]])
    d = np.abs(one[T]) - np.abs(main_[T]); b = np.random.default_rng(1).integers(0, len(d), (4000, len(d))); print("area models against one model, mean log error gain", f"{d.mean():.4f}, 95% {np.quantile(d[b].mean(1),[.025,.975]).round(4)}")
    A_, B_ = A["lbsf"][i], A["price"][i]; est = np.exp(e[T]) * B_[T]; print("average value against average price", f"{est.mean()/B_[T].mean()-1:+.1%}", "| middle", f"{np.median(est)/np.median(B_[T])-1:+.1%}")
    if LIVE: import json; x = lambda m: round(g(e[T & m]), 1); json.dump({"test_sales": int(T.sum()), "test_miss_pct": x(T), "test_miss_manhattan_pct": x(ar == 0), "test_miss_brooklyn_pct": x(ar == 1), "test_miss_other_pct": x(ar == 2), "test_miss_mn_bk_pct": x(ar < 2), "random_nearby_miss_pct": round(float(np.mean([g(r[T][:, j]) for j in range(50)])), 1)}, open(K.CACHE / "err" / "areas_test.json", "w"))
    for v, c in log.items(): print(v, *[f"\n     {AREAS[k]:15s} {say(CONF[c[k]])}" for k in range(3)])
if __name__ == "__main__": main()
