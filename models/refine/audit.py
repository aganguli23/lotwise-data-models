"""Factor audit on sales known before the test (commercial sites, 2012 to Sep 2024): overlap between factors (rank correlation, variance
inflation, condition number), how many lot profile components are more than noise (Marchenko-Pastur), and each factor's predictive rank
correlation by quarter (information coefficient) with false discovery control, alone and after the stronger factors are taken out."""
import sys
import numpy as np
from scipy.stats import rankdata, t as tdist
import core as K
from core import A, PAIR, P, CUT, LEAD, med, blend, WH

def vif(X):
    Z = (X - X.mean(0)) / X.std(0); C = np.corrcoef(Z.T); return np.diag(np.linalg.pinv(C)), np.linalg.cond(C)

def bh(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 1.
    for r in range(len(p) - 1, -1, -1): m = min(m, p[o[r]] * len(p) / (r + 1)); q[o[r]] = m
    return q

def main():
    K.load(2010); Q = [q for q in K.queries(2012) if q["t"] + LEAD < CUT - LEAD]; print(f"{len(Q)} sites, {sum(len(q['c']) for q in Q)} site and comp pairs; need a window over 2 years: {np.mean([q['yrs'] > 2 for q in Q]):.0%}")
    n, p = A["Zfit"].sum(), A["Z"].shape[1]; edge = (1 + np.sqrt(p / n)) ** 2; e = A["eig"]; print(f"\nLOT PROFILE: {p} facts, {n} lots. Noise ceiling (Marchenko-Pastur) {edge:.2f}: {int((e > edge).sum())} components above it, holding {e[e > edge].sum() / e.sum():.0%} of the variance (we feed the picker 40)")
    base = [k for k in PAIR if not k.startswith("pc")]; rng = np.random.default_rng(0)
    S = np.concatenate([q["X"][rng.choice(len(q["c"]), min(12, len(q["c"])), replace=False)] for q in Q]).astype(float); R = np.apply_along_axis(rankdata, 0, S)
    b = [P[k] for k in base]; v, c = vif(R[:, b]); C = np.corrcoef(R[:, b].T)
    print(f"\nPAIR FACTORS overlap: condition number {c:.0f}"); print("  VIF:", ", ".join(f"{k} {x:.1f}" for x, k in sorted(zip(v, base), reverse=True)[:10]))
    print("  pairs over 0.5:", "; ".join(f"{base[i]} ~ {base[j]} {C[i, j]:+.2f}" for i in range(len(base)) for j in range(i) if abs(C[i, j]) > .5))
    # information coefficient: inside each site's candidate list, does a smaller gap go with a closer price?
    qtr = np.array([(q["t"] + LEAD) // 91 for q in Q])
    def ic(resid=None):
        out = np.full((len(Q), len(PAIR)), np.nan)
        for a, q in enumerate(Q):
            if len(q["c"]) < 12: continue
            e_ = rankdata(np.abs(q["y"] - q["a"])); X = np.apply_along_axis(rankdata, 0, q["X"])
            if resid is not None:
                H = np.column_stack([np.ones(len(e_)), X[:, resid]]); B = np.linalg.lstsq(H, np.column_stack([e_, X]), rcond=None)[0]; M = np.column_stack([e_, X]) - H @ B; e_, X = M[:, 0], M[:, 1:]
            s = X.std(0); ok = s > 1e-6; out[a, ok] = ((X[:, ok] - X[:, ok].mean(0)) * (e_ - e_.mean())[:, None]).mean(0) / (s[ok] * e_.std())
        Y = np.array([np.nanmean(out[qtr == u], 0) for u in np.unique(qtr) if (qtr == u).sum() >= 15]); m, s = np.nanmean(Y, 0), np.nanstd(Y, 0, ddof=1); tt = m / (s / np.sqrt(np.isfinite(Y).sum(0)))
        pv = 2 * tdist.sf(np.abs(tt), np.isfinite(Y).sum(0) - 1); pv = np.where(np.isfinite(pv), pv, 1); return m, tt, bh(pv), np.nanmean(np.sign(Y) == np.sign(m), 0)
    good = np.array([-1 if k in ("same_nta", "same_family", "same_zone", "same_class", "both_open_land") else 1 for k in PAIR])
    m, tt, fd, st = ic(); order = np.argsort(-np.abs(tt)); kept = []
    print("\nPAIR FACTORS alone: IC (rank correlation between the gap and the price gap), t over quarters, false discovery rate, share of quarters with the same sign")
    for j in order[:34]: print(f"  {PAIR[j]:16s} IC {m[j]:+.3f} t {tt[j]:+5.1f} fdr {fd[j]:.0e} same sign {st[j]:.0%}{'   WRONG WAY' if m[j] * good[j] < 0 and fd[j] < .05 else ''}")
    print("  components passing 1% false discovery:", sum(fd[P[f'pc{j}']] < .01 for j in range(40)), "of 40")
    for step in range(16):                              # forward selection: add the factor with the strongest signal left after those already in
        m, tt, fd, st = ic(kept or None); tt = np.where(np.isin(np.arange(len(PAIR)), kept), 0, tt); j = int(np.argmax(np.where(m * good > 0, np.abs(tt), 0)))
        if fd[j] > .01: break
        kept.append(j); print(f"  + {PAIR[j]:16s} adds IC {m[j]:+.3f} t {tt[j]:+.1f}")
    v, c = vif(R[:, kept]); print("KEPT:", [PAIR[j] for j in kept], f"max VIF {v.max():.1f}, condition number {c:.0f}")

if __name__ == "__main__": main()
