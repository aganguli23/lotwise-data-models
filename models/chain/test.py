"""The locked chain against the live version. LOCK was chosen on 2016 to 2020 (chain.py) before this was first run.
Walk forward with a window of constant length: every year from 2016 is valued by a model trained on the years right before it. Test: 2021 to 2024."""
from chain import *
from scipy.stats import wilcoxon
LOCK = {"val": ("pair",), "adj": "fund", "l2": 1e-2, "area": np.inf}                  # area inf: one set of weights for the whole city (2026-12-16, separate ones were no better)
OFF = {"without validation": {**LOCK, "val": ()}, "without adjustment": "adj", "without similarity": "sim", "one city model, no area offsets": {**LOCK, "area": np.inf}}

def errs(years, VQ, cfg=LOCK, cut=None, N=None):
    e = np.full((len(F["n"]), 7), np.nan); Ms = {}
    for v in years:
        T, Nv, q, _ = VQ[v]; M = train(T, q, cfg if isinstance(cfg, dict) else LOCK); Ms[v] = M; n = Nv if N is None else N
        if cfg == "adj": M = {**M, "adj": M["adj"] * 0}
        if cfg == "sim": w = M["w"].copy(); w[:, :-1] = 0; M = {**M, "w": w}
        e[n] = value_(n, q, M)
    return e, Ms
def cell(a, b, m):
    d = np.abs(a[m]) - np.abs(b[m]); d = d[np.isfinite(d) & (np.abs(d) > 1e-12)]; return f"{g_(b[m]):5.1f}% -> {g_(a[m]):5.1f}%   mean log error {mae(b[m]):.4f} -> {mae(a[m]):.4f}   p {wilcoxon(d).pvalue:.3f}   lean {100*np.expm1(np.nanmedian(b[m])):+.1f}% -> {100*np.expm1(np.nanmedian(a[m])):+.1f}%   n {m.sum()}"

def main():
    load(); d, ar = F["day"], F["ar"]; ys = range(2016, NOW + 1); VQ = build(ys); E, Ms = errs(ys, VQ); e = E[:, 0]; yr = lambda v: (d >= D(v, 1, 1)) & (d < D(v + 1, 1, 1)); t = (d >= CUT) & (d < D(2025, 1, 1)); f = K.CACHE / "err" / "live_err.npy"; live = np.full(len(d), np.nan); old = np.load(f) if f.exists() else []
    if len(old) == (d < D(2025, 1, 1)).sum(): live[:len(old)] = old                       # the older rule based version, when it was run on the same data
    line = lambda n, m: print(f"  {n:24s} {g_(e[m]):5.1f}%   log error {mae(e[m]):.4f}   within 25% {np.mean(np.abs(np.expm1(e[m])) < .25):.0%}   lean {100*np.expm1(np.nanmedian(e[m])):+.1f}%   n {m.sum()}" + (f"   rule based {g_(live[m]):.1f}% {mae(live[m]):.4f}, p {wilcoxon((lambda x: x[np.abs(x) > 1e-12])(np.abs(e[m]) - np.abs(live[m]))).pvalue:.3f}" if np.isfinite(live[m]).all() else ""))
    print(f"{WINDOW}/1, no gap"); line("2016 to 2020 (design)", (d >= D(2016, 1, 1)) & (d < CUT)); line("TEST 2021 to 2024", t); [line(AREAS[r], t & (ar == r)) for r in range(3)]; line("2025 to 2026", d >= D(2025, 1, 1)); print("by year"); [line(f"{v - WINDOW} to {v - 1} -> {v} ({len(VQ[v][0])})", yr(v)) for v in ys]
    print(f"test comps used {E[t, 1].mean():.1f}, distance {E[t, 3].mean():.2f} km, age {E[t, 4].mean():.2f} years, adjustment {100*np.expm1(E[t, 5].mean()):.0f}%"); print("what each part adds (test)")
    for n, c in OFF.items(): x = errs(TEST, VQ, c)[0][:, 0]; k = np.abs(x[t]) - np.abs(e[t]); print(f"  {n:34s} {g_(x[t]):.1f}% {mae(x[t]):.4f}  p {wilcoxon(k[np.abs(k) > 1e-12]).pvalue:.4f}")
    np.save(K.CACHE / "err" / "chain_err.npy", e)
if __name__ == "__main__": main()
