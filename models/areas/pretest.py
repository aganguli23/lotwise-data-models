"""Pre-test view only (2016 to 2020): how strongly areas should lean on the city, and which kind of model each area prefers. Test years are cut off on load."""
import pickle
import numpy as np
from scipy.stats import wilcoxon
from walk import *
Z = pickle.load(open(OUT, "rb")); ok = Z["day"] < CUT; E, day, known, ar = Z["E"][ok], Z["day"][ok], Z["known"][ok], Z["ar"][ok]
g = lambda e: 100 * np.expm1(np.nanmedian(np.abs(e))); m = lambda e: np.nanmean(np.abs(e)); pre = day >= D(2016, 1, 1); Y = range(2016, 2021)
print("pre-test sites", pre.sum(), [int((pre & (ar == k)).sum()) for k in range(3)])
print("\nplaying the game, by KAPPA: typical miss and mean log error: all, then by area")
R = {}
for kap in KAPPAS:
    e, log = play(E, day, known, ar, Y, kap); R[kap] = e; print(f"{kap:>11}", f"{g(e[pre]):.1f}% {m(e[pre]):.4f} |", "  ".join(f"{g(e[pre & (ar == k)]):.1f}% {m(e[pre & (ar == k)]):.4f}" for k in range(3)))
best = min(KAPPAS, key=lambda k: m(R[k][pre])); print("KAPPA", best)
for kap in KAPPAS[:-1]: a, b = np.abs(R[kap][pre]), np.abs(R[10 ** 9][pre]); o = np.isfinite(a + b); d = a[o] - b[o]; print(f"  kappa {kap} against one model for the city: p {wilcoxon(d).pvalue if (d != 0).any() else 1:.2f}")
_, log = play(E, day, known, ar, Y, best)
for v, c in log.items(): print(v, *[f"\n     {AREAS[k]:15s} {say(CONF[c[k]])}" for k in range(3)])
print("\nkind of weights, each at its own best grid from earlier years only (same KAPPA): typical miss / mean log error")
for kd in KIND:
    col = [j for j, c in enumerate(CONF) if c[0] == kd]; EE = np.full_like(E, np.nan); EE[:, col] = E[:, col]; e, _ = play(EE, day, known, ar, Y, best); print(f"  {kd:10s}", f"{g(e[pre]):.1f}% {m(e[pre]):.4f} |", "  ".join(f"{g(e[pre & (ar == k)]):.1f}% {m(e[pre & (ar == k)]):.4f}" for k in range(3)))
for name, pos, vals in (("distance", 2, CAP), ("years back", 3, WIN), ("adjust", 1, LAM), ("count", 4, range(3))):
    print(f"\n{name} (average over the other settings, mean log error)")
    for x in vals: col = [j for j, c in enumerate(CONF) if c[pos] == x]; print(f"  {str(x):5s}", "  ".join(f"{m(E[pre & (ar == k)][:, col]):.4f}" for k in range(3)))
print("\nfundamentals learner, mean log error of its own score"); y = A["y"] if "y" in A else None
