"""What drives the errors? Discovery sales only (see error_frame.py), then candidate fixes confirmed once on the test sales."""
import pickle, sys, warnings
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon
warnings.filterwarnings("ignore")
F = [f for f in pickle.load(open(Path(__file__).resolve().parents[2] / "pipelines/.cache/err/frame.pkl", "rb")) if f["core"]]
K = list(F[0]["X"]); X = np.array([[f["X"][k] for k in K] for f in F], float); r = np.array([f["act"] - f["pred"] for f in F]); te = np.array([f["test"] for f in F]); dy = np.array([f["day"] for f in F])
D = np.nonzero(~te)[0]; D = D[np.argsort(dy[D])]; mb = np.isin([f["boro"] for f in F], ["Manhattan", "Brooklyn"]); B = np.array([f["boro"] for f in F])
cls = np.array([next((k[7:] for k in K if k.startswith("class:") and f["X"][k]), "vacant" if f["X"]["no building (vacant)"] else "other") for f in F])
pct = lambda v: 100 * np.expm1(v); miss = lambda e: pct(np.median(np.abs(e)))

def noise():
    """How far apart do two near identical sites sell? Pairs within 300 m, 12 months, similar size and same FAR, different lots."""
    la, lo = (np.array([f[k] for f in F]) for k in ("lat", "lon")); y = np.array([f["act"] for f in F]); ls, fa = X[:, K.index("log buildable SF")], X[:, K.index("max FAR")]
    for nm, extra in (("any", lambda i, j: True), ("same building class", lambda i, j: cls[i] == cls[j])):
        for g, m in (("all", np.ones(len(F), bool)), ("MN+BK", mb)):
            d = []
            for i in np.nonzero(m)[0]:
                j = np.nonzero((np.hypot((la - la[i]) * 111.2, (lo - lo[i]) * 84.3) < .3) & (np.abs(dy - dy[i]) < 365) & (np.abs(ls - ls[i]) < .25) & (np.abs(fa - fa[i]) < .3) & (np.arange(len(F)) > i))[0]
                d += [abs(y[i] - y[k]) for k in j if extra(i, k)]
            print(f"  twin sites, {nm}, {g}: {len(d)} pairs, typical gap {pct(np.median(d)):.0f}%")

def main():
    print(f"discovery {len(D)} miss {miss(r[D]):.1f}, test {te.sum()} miss {miss(r[te]):.1f}"); noise()
    print("\nBY WHAT WAS SOLD (discovery): share, typical miss, lean of our estimate, share of total squared error")
    for c in sorted(set(cls), key=lambda c: -(cls[D] == c).sum()):
        m = D[cls[D] == c]
        if len(m) > 25: print(f"  {c:12s} n={len(m):5d} {len(m)/len(D):4.0%} miss {miss(r[m]):5.1f} lean {pct(np.median(-r[m])):+6.1f}  sq err share {(r[m]**2).sum()/(r[D]**2).sum():.0%} | median price vs as-is building {np.nanmedian(np.array([F[i]['act'] for i in m]) - (X[m, K.index('as-is building value vs estimate')] + np.array([F[i]['pred'] for i in m]))):+.2f}")
    print("\nRANK CORRELATION with: direction of error (+ = we were too LOW) | size of error | size of error MN+BK"); rows = []
    for j, k in enumerate(K):
        ok = D[np.isfinite(X[D, j])]
        if len(ok) < 300 or np.std(X[ok, j]) == 0: continue
        a, p1 = spearmanr(X[ok, j], r[ok]); b, p2 = spearmanr(X[ok, j], np.abs(r[ok])); o2 = ok[mb[ok]]; c = spearmanr(X[o2, j], np.abs(r[o2]))[0]; c2 = spearmanr(X[o2, j], r[o2])[0]
        rows.append((k, a, p1, b, p2, c2, c, len(ok)))
    for t in sorted(rows, key=lambda t: -max(abs(t[1]), abs(t[3]))): print(f"  {t[0]:38s} dir {t[1]:+.2f} (p {t[2]:.0e})  size {t[3]:+.2f} (p {t[4]:.0e})  MN+BK dir {t[5]:+.2f} size {t[6]:+.2f}  n={t[7]}")
    print("\nSHAPE: median error (+ = we were too LOW, %) across fifths of each factor; R2 of error, linear / + square / + cube (5 fold)")
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    def cv(Z, y):
        e = np.zeros(len(y))
        for a, b in KFold(5, shuffle=True, random_state=0).split(Z): e[b] = y[b] - Ridge(1.).fit(Z[a], y[a]).predict(Z[b])
        return 100 * (1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
    top = [t[0] for t in sorted(rows, key=lambda t: -abs(t[1]))[:18]]
    for k in top:
        j = K.index(k); ok = D[np.isfinite(X[D, j])]; x = X[ok, j]; y = np.clip(r[ok], -1.5, 1.5); z = (np.clip(x, *np.quantile(x, [.01, .99])) - x.mean()) / (x.std() or 1); q = np.array_split(np.argsort(x, kind="stable"), 5)
        print(f"  {k:38s} {' '.join(f'{pct(np.median(y[i])):+5.0f}' for i in q)}   R2 {cv(z[:, None], y):4.1f} / {cv(np.stack([z, z**2], 1), y):4.1f} / {cv(np.stack([z, z**2, z**3], 1), y):4.1f}")
    print("\nHINDSIGHT (diagnosis only):")
    for k in F[0]["later"]:
        x = np.array([F[i]["later"][k] for i in D]); print(f"  {k}: dir {spearmanr(x, r[D])[0]:+.2f} size {spearmanr(x, np.abs(r[D]))[0]:+.2f}")

if __name__ == "__main__": main()
