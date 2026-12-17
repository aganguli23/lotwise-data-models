"""Is the pooled 3 area forecast of predict.py real? The same forecast with and without the outside signals, for every constant window from 4 to 9 years, against the better
simple estimate: the area's own spread over a longer stretch. If signals matter they must beat drift back alone."""
from predict import *
def main():
    K.load(2010); day, known, y, ar = A["day"], np.maximum(A["day"], A["permit"]), A["y"], area(A["boro"]); start = lambda k: D(Q0 + k // 4, 3 * (k % 4) + 1, 1); z = np.load(K.CACHE / "err" / "spread.npz"); P, M = z["P"], z["M"]; N = list(z["names"]); X = z["X"]
    S = lambda a, f, t, d: np.log(sd(y[(day >= start(f)) & (day < qe[t]) & (known < d) & (ar == a)])); mac = ["1 yr change: NY expensive homes vs cheap homes", "1 yr change: 30 year mortgage rate", "corporate bond risk premium", "1 yr change: NY metro building permits", "Manhattan premium, ordinary buildings", "1 yr change: ordinary building sales count"]; MX = np.array([X[N.index(n)] for n in mac]).T
    def ridge(x, m, x0, l, pen): mu, s = x.mean(0), np.where(x.std(0) > 1e-9, x.std(0), 1); U = (x - mu) / s; return m.mean() + np.clip((x0 - mu) / s, -2.5, 2.5) @ np.linalg.solve(U.T @ U + len(U) * np.diag(l * pen), U.T @ (m - m.mean()))
    LV = {(a, T, q): S(a, T - q + 1, T, qe[T]) for a in range(3) for T in range(3, NQ) for q in (4, 12, 20) if T - q + 1 >= 0}
    print("3 areas, next 4 quarters. R2 against no change; p against the line above it in the same window (one sided)\nwindow  quarters   drift back, pooled   + outside signals (p)    area's own last 3 years   last 5 years   corr of drift, +signals | by area R2 of + signals")
    for W_ in (16, 20, 24, 28, 32, 36):
        Ts = [T for T in range(7 + W_ + 3, NQ - 4)]; o = {k: {} for k in "abcde"}
        for T in Ts:
            tr = np.arange(T - 4 - W_ + 1, T - 3); ok = [(b, t) for b in range(3) for t in tr if np.isfinite(LV[b, t, 4])]; m = np.array([np.log(sd(y[(day >= qe[t]) & (day < qe[t + 4]) & (known < qe[T]) & (ar == b)])) - LV[b, t, 4] for b, t in ok]); g = np.isfinite(m); ok = [k for k, v in zip(ok, g) if v]; m = m[g]; b0 = np.array([[LV[b, t, 4], *np.eye(3)[b]] for b, t in ok]); ms = np.array([np.nan_to_num(MX[t]) for _, t in ok])
            for a in range(3):
                if not (np.isfinite(M[a][T]) and np.isfinite(LV[a, T, 4])): continue
                x0 = np.r_[LV[a, T, 4], np.eye(3)[a]]; o["a"][a, T] = M[a][T]; o["b"][a, T] = ridge(b0, m, x0, .05, np.ones(4)); o["c"][a, T] = ridge(np.hstack([b0, ms]), m, np.r_[x0, np.nan_to_num(MX[T])], 1., np.r_[np.full(4, .05), np.full(len(mac), .5)]); o["d"][a, T] = LV[a, T, 12] - LV[a, T, 4]; o["e"][a, T] = LV[a, T, 20] - LV[a, T, 4]
        ks = list(o["a"]); act = np.array([o["a"][k] for k in ks]); pr = {k: np.array([o[k][j] for j in ks]) for k in "bcde"}; r2 = lambda p, s=slice(None): 1 - np.mean((act - p)[s] ** 2) / np.mean(act[s] ** 2)
        d = (act - pr["b"]) ** 2 - (act - pr["c"]) ** 2; d = np.array([d[[k[1] == T for k in ks]].mean() for T in Ts]); u = d - d.mean(); v = (u @ u + 2 * sum((1 - l / 5) * (u[l:] @ u[:-l]) for l in range(1, 5))) / len(d); p = tdist.sf(d.mean() / np.sqrt(max(v, 1e-12) / len(d)), max(len(d) / 4 - 1, 2)); aa = np.array([k[0] for k in ks])
        print(f"{W_//4} years   {len(Ts)}          {r2(pr['b']):+.2f}                 {r2(pr['c']):+.2f} (p {p:.2f})            {r2(pr['d']):+.2f}                    {r2(pr['e']):+.2f}          {np.corrcoef(pr['b'], act)[0,1]:+.2f} {np.corrcoef(pr['c'], act)[0,1]:+.2f}  | " + " ".join(f"{n} {r2(pr['b'], aa == i):+.2f}/{r2(pr['c'], aa == i):+.2f}" for i, n in enumerate(("MN", "BK", "other"))))
if __name__ == "__main__": main()
