"""Follow up to predict.py: how much movement is real, is any part of the spread or horizon predictable, and what is the best real time ESTIMATE of next year's spread.
Same rules: real time data only, constant windows, training rows only once their own future is over."""
from predict import *
def main():
    K.load(2010); day, known, y = A["day"], np.maximum(A["day"], A["permit"]), A["y"]; ar = area(A["boro"]); nta = A["nta"]; z = np.load(K.CACHE / "err" / "spread.npz"); X, names = z["X"], list(z["names"]); start = lambda k: D(Q0 + k // 4, 3 * (k % 4) + 1, 1); rng = np.random.default_rng(0)
    def inside(m):
        u, g = np.unique(nta[m], return_inverse=True); n = np.bincount(g); r = (y[m] - (np.bincount(g, y[m]) / n)[g]); return np.log(np.sqrt((r ** 2).sum() / max(m.sum() - len(u), 1)))
    STAT = {"spread, whole city": lambda m: np.log(np.std(y[m], ddof=1)), "spread inside neighborhoods": inside, "Manhattan premium over the rest": lambda m: np.median(y[m & (ar == 0)]) - np.median(y[m & (ar != 0)]), "spread between the middle half (robust)": lambda m: np.log(np.subtract(*np.quantile(y[m], [.75, .25])))}
    win = lambda a, b, asof=10 ** 9: (day >= start(a)) & (day < qe[b]) & (known < asof)
    print("1. HOW MUCH MOVEMENT IS REAL (last 4 quarters to next 4, all sales known)\n" + " " * 42 + "movement sd   from sampling alone   real share   real share without 2018Q1 to 2019Q3")
    for n, f in STAT.items():
        Ts = np.arange(7, NQ - 4); mv = np.array([f(win(T + 1, T + 4)) - f(win(T - 3, T)) for T in Ts]); nv = []
        for T in Ts:
            v = 0
            for a, b in ((T + 1, T + 4), (T - 3, T)):
                ix = np.nonzero(win(a, b))[0]; bs = []
                for _ in range(60): w = ix[rng.integers(0, len(ix), len(ix))]; bs.append(_stat(n, w, y, ar, nta))
                v += np.var(bs)
            nv.append(v)
        nv = np.array(nv); o = ~((Ts >= 32) & (Ts <= 38)); sh = lambda k: max(0, 1 - nv[k].mean() / np.mean(mv[k] ** 2)); print(f"  {n:40s} {np.sqrt(np.mean(mv**2)):.3f}          {np.sqrt(nv.mean()):.3f}               {sh(slice(None)):.0%}          {sh(o):.0%}")
    print("\n2. FORECASTS OF MOVEMENT, real time, 5 year constant window: R2 against no change (p one sided) | direction right\n" + " " * 54 + "".join(f"{s:>25s}" for s in ("fitted drift back", "average of all signals", "FRED only", "ridge on 8", "best 3 in window")))
    good = np.isfinite(X[:, 7:NQ - 2]).mean(1) > .9; ns = [n for n, g in zip(names, good) if g]; Z = np.where(np.isfinite(X[good]), X[good], 0).T; FR = fred(); mac = np.array([n.replace("1 yr change: ", "") in FR for n in ns])
    core = [ns.index(n) for n in ["spread now (high = room to fall)", "1 yr change: site price level", "Manhattan premium, ordinary buildings", "1 yr change: ordinary building sales count", "1 yr change: NY expensive homes vs cheap homes", "1 yr change: 30 year mortgage rate", "corporate bond risk premium", "1 yr change: NY metro building permits"]]
    def ols(x, m, x0): c = x - x.mean(0); s = (c ** 2).sum(0); b = np.where(s > 1e-12, (c * (m - m.mean())[:, None]).sum(0) / np.where(s > 1e-12, s, 1), 0); sd_ = x.std(0); return m.mean() + b * np.clip(x0 - x.mean(0), -2.5 * sd_, 2.5 * sd_)
    def ridge(x, m, x0, l): mu, s = x.mean(0), np.where(x.std(0) > 1e-9, x.std(0), 1); U = (x - mu) / s; return m.mean() + np.clip((x0 - mu) / s, -2.5, 2.5) @ np.linalg.solve(U.T @ U + l * len(U) * np.eye(U.shape[1]), U.T @ (m - m.mean()))
    for n, f in STAT.items():
        for h in (2, 4, 8):
            Ts = [T for T in range(7 + 20 + h - 1, NQ - h)]; R = {k: [] for k in range(5)}; act = []
            for T in Ts:
                asof = qe[T]; tr = np.arange(T - h - 19, T - h + 1); now = lambda t, d: f(win(t - 3, t, d)); m = np.array([f(win(t + 1, t + h, asof)) - now(t, qe[t]) for t in tr]); lv = np.array([now(t, qe[t]) for t in tr]); l0 = now(T, asof); act.append(f(win(T + 1, T + h)) - l0); bz = np.abs(np.corrcoef(Z[tr].T, m)[-1, :-1]); bz = np.nan_to_num(bz); top = np.argsort(-bz)[:3]; u = ols(Z[tr], m, Z[T])
                for k, v in enumerate((ols(lv[:, None], m, np.array([l0]))[0], u.mean(), u[mac].mean(), ridge(Z[tr][:, core], m, Z[T][core], .5), ridge(Z[tr][:, top], m, Z[T][top], .3))): R[k].append(v)
            act = np.array(act); s = ""
            for k in range(5):
                p = np.array(R[k]); d = act ** 2 - (act - p) ** 2; u = d - d.mean(); v = (u @ u + 2 * sum((1 - l / (h + 1)) * (u[l:] @ u[:-l]) for l in range(1, h + 1))) / len(d); s += f"{1-np.mean((act-p)**2)/np.mean(act**2):+11.2f} (p {tdist.sf(d.mean()/np.sqrt(max(v,1e-12)/len(d)), max(len(d)/h-1,2)):.2f}) {np.mean(np.sign(p)==np.sign(act)):4.0%}"
            print(f"  {n:40s} next {h} quarters {s}   n {len(Ts)}")
    print("\n3. BEST REAL TIME ESTIMATE OF NEXT YEAR'S SPREAD (level, whole city and inside neighborhoods): average miss in %, made 2015Q1 to 2025Q3 | 2020 on")
    for n in ("spread, whole city", "spread inside neighborhoods"):
        f = STAT[n]; Ts = np.arange(20, NQ - 4); act = np.array([f(win(T + 1, T + 4)) for T in Ts])
        for lb, g in [(f"last {q//4 if q % 4 == 0 else q/4} years", lambda T, q=q: f(win(T - q + 1, T, qe[T]))) for q in (2, 4, 6, 8, 12, 16, 20)] + [("half last year, half last 3 years", lambda T: (f(win(T - 3, T, qe[T])) + f(win(T - 11, T, qe[T]))) / 2)]:
            e = np.abs(np.array([g(T) for T in Ts]) - act); print(f"  {n:30s} {lb:36s} {100*np.expm1(e.mean()):.1f}%   {100*np.expm1(e[Ts >= 40].mean()):.1f}%")
    e = np.load(K.CACHE / "err" / "chain_err.npy"); Q_i = np.nonzero(day >= D(2010, 1, 1))[0]; E = np.full(len(day), np.nan); E[Q_i[:len(e)]] = np.abs(e); print("\n4. DOES IT MATTER FOR THE MODEL? share of sales inside a simple fixed range aimed at 2 in 3 sales, by year\n  range set from:              " + " ".join(f"{v:>6d}" for v in range(2018, 2027)) + "    average distance from 67%")
    for lb, g in (("errors of 2016 to 2017 only", lambda v: (day >= D(2016, 1, 1)) & (day < D(2018, 1, 1))), ("errors of the last year", lambda v: (day >= D(v - 1, 1, 1)) & (known < D(v, 1, 1))), ("errors of the last 2 years", lambda v: (day >= D(v - 2, 1, 1)) & (known < D(v, 1, 1))), ("errors of the last 4 years", lambda v: (day >= D(max(v - 4, 2016), 1, 1)) & (known < D(v, 1, 1)))):
        c = []
        for v in range(2018, 2027): q = np.nanquantile(E[g(v)], .667); k = (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1)) & np.isfinite(E); c.append(np.mean(E[k] <= q))
        print(f"  {lb:28s} " + " ".join(f"{x:6.0%}" for x in c) + f"    {100*np.mean(np.abs(np.array(c)-.667)):.1f} points")
def _stat(n, w, y, ar, nta):
    v = y[w]
    if n.startswith("spread, whole"): return np.log(v.std(ddof=1))
    if n.startswith("Manhattan"): return np.median(v[ar[w] == 0]) - np.median(v[ar[w] != 0])
    if n.startswith("spread between"): return np.log(np.subtract(*np.quantile(v, [.75, .25])))
    u, g = np.unique(nta[w], return_inverse=True); c = np.bincount(g); r = v - (np.bincount(g, v) / c)[g]; # resampled twins shrink the inside spread a little, the same way in every draw
    return np.log(np.sqrt((r ** 2).sum() / max(len(v) - len(u), 1)))
if __name__ == "__main__": main()
