"""Can the spread of development site prices be predicted? (2026-12-14, research only, nothing here is installed)
Spread S = standard deviation of log $/BSF across site sales. Movement at quarter T = log S of the next 4 quarters minus log S of the last 4. Every quarter 2011 to
2025, for the city and for Manhattan, Brooklyn and the other boroughs. In real time: the last 4 quarters only hold sales whose permit was already filed at T, a training
row is used only once its own next 4 quarters are over, and FRED series enter with their publication delay. Windows have a constant length.
Forecasts: no change | back to average | each signal alone | average of all single signal forecasts | ridge on all | the few best inside the window | ridge on a panel of 3 areas."""
import sys, csv
from datetime import date
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, t as tdist
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "areas"))
from base import *
from lotwise import db
Q0, NQ = 2010, 67                                             # 2010 Q1 to 2026 Q3
qe = np.array([D(Q0 + (k + 1) // 4, 3 * ((k + 1) % 4) + 1, 1) for k in range(NQ)])      # first day after quarter k
lab = lambda k: f"{Q0 + k // 4}Q{k % 4 + 1}"

def fred():
    """{name: value known at the end of each quarter}: quarter average, shifted by `lag` quarters for late releases. (id, name, lag, log?)"""
    L = [("NYXRSA", "home prices NY", 1, 1), ("DGS10", "10 year Treasury", 0, 0), ("MORTGAGE30US", "30 year mortgage rate", 0, 0), ("FEDFUNDS", "Fed funds rate", 0, 0), ("BAA10Y", "corporate bond risk premium", 0, 0), ("T10Y2Y", "yield curve 10y minus 2y", 0, 0), ("DFII10", "real 10 year rate", 0, 0),
         ("VIXCLS", "stock volatility (VIX)", 0, 0), ("DTWEXBGS", "dollar index", 0, 1), ("DRTSCILM", "banks tightening business loans", 0, 0), ("NEWY636BPPRIVSA", "NY metro building permits", 0, 1), ("SMS36935610000000001", "NYC jobs", 0, 1), ("CUURA101SEHA", "NY rents (CPI)", 0, 1),
         ("WPUSI012011", "construction material costs", 0, 1), ("NFCI", "financial conditions", 0, 0), ("DSPIC96", "real US income", 1, 1)]
    def q(i):
        v = {}
        for r in list(csv.reader(open(K.CACHE / "fred" / f"{i}.csv")))[1:]:
            if len(r) > 1 and r[1] not in ("", "."): y, m = int(r[0][:4]), int(r[0][5:7]); v.setdefault((y - Q0) * 4 + (m - 1) // 3, []).append(float(r[1]))
        return v
    def ser(i, lag, lg): v = q(i); x = np.array([np.mean(v[k - lag]) if k - lag in v else np.nan for k in range(-8, NQ)]); return np.log(x) if lg else x
    S = {n: ser(i, lag, lg) for i, n, lag, lg in L}; hi, mid, lo, co, al = (ser(i, 1, 1) for i in ("NYXRHTSA", "NYXRMTSA", "NYXRLTSA", "NYXRCSA", "NYXRSA")); S["NY expensive homes vs cheap homes"] = hi - lo; S["NY condos vs all homes"] = co - al; return S

def sd(v): return float(np.std(v, ddof=1)) if len(v) >= 5 else np.nan
def main():
    K.load(2010); db.pool = type(db.pool)(db.pool.conninfo, open=True, kwargs=db.pool.kwargs); day, known, y = A["day"], np.maximum(A["day"], A["permit"]), A["y"]; ar = area(A["boro"]); z = np.load(K.CACHE / "err" / "buildings.npz"); ps = z["price"] / np.maximum(z["gsf"], 1)
    ok = (z["gsf"] > 300) & (ps > 30) & (ps < 5000) & np.isin(z["cls"], ["walkup", "mixed", "industrial", "garage", "retail", "elevator"]) & (z["price"] > 250000); bd, bl = z["day"][ok], np.log(ps[ok]); ba = np.array([{"1": 0, "3": 1}.get(str(b)[0], 2) for b in z["bbl"][ok]]); bt = z["day"]
    start = lambda k: D(Q0 + k // 4, 3 * (k % 4) + 1, 1); MN = lambda v, a: np.nanmedian(v[a == 0]) - np.nanmedian(v[a != 0])
    nb = np.array([r["d"] for r in db.all("SELECT (first_permit_date - DATE '2000-01-01') d FROM dev_sites WHERE first_permit_date IS NOT NULL")])
    def past(T, a, asof):                                      # last 4 quarters as they looked on day asof
        m = (day >= start(T - 3)) & (day < qe[T]) & (known < asof) & ((ar == a) | (a == 3)); return m
    def nxt(T, a): m = (day >= qe[T]) & (day < qe[T + 4]) & ((ar == a) | (a == 3)); return m
    FR = fred(); R = range(3, NQ - 4); P, M, I = {}, {}, {}
    for a in range(4):
        P[a] = np.array([np.log(sd(y[past(T, a, qe[T])])) if T >= 3 else np.nan for T in range(NQ)]); M[a] = np.array([np.log(sd(y[nxt(T, a)])) - P[a][T] if T in R else np.nan for T in range(NQ)])
    def inside(a):                                             # own signals, each over the last 4 quarters
        S = {}; w = lambda f: np.array([np.nan] * 8 + [f(T) if T >= 3 else np.nan for T in range(NQ)]); bm = lambda T: (bd >= start(T - 3)) & (bd < qe[T]) & ((ba == a) | (a == 3)); S["spread now (high = room to fall)"] = np.r_[[np.nan] * 8, P[a]]
        S["site sales count"] = w(lambda T: np.log(past(T, a, qe[T]).sum())); S["site price level"] = w(lambda T: np.median(y[past(T, a, qe[T])])); S["share of sites over $10M"] = w(lambda T: np.mean(A["price"][past(T, a, qe[T])] > 1e7)); S["spread of ordinary building prices"] = w(lambda T: np.log(sd(bl[bm(T)]))); S["ordinary building sales count"] = w(lambda T: np.log(bm(T).sum())); S["ordinary building price level"] = w(lambda T: np.median(bl[bm(T)]))
        S["Manhattan premium, sites"] = w(lambda T: MN(y[past(T, 3, qe[T])], ar[past(T, 3, qe[T])])); S["Manhattan premium, ordinary buildings"] = w(lambda T: (lambda m: MN(bl[m], ba[m]))((bd >= start(T - 3)) & (bd < qe[T]))); S["sites outside the core, share"] = w(lambda T: np.mean(ar[past(T, 3, qe[T])] == 2)); S["top tenth vs middle, sites"] = w(lambda T: (lambda v: np.quantile(v, .9) - np.median(v))(y[past(T, a, qe[T])])); S["bottom tenth vs middle, sites"] = w(lambda T: (lambda v: np.median(v) - np.quantile(v, .1))(y[past(T, a, qe[T])])); return S
    X = {}
    for a in range(4):                                         # every signal as a level and as its change over a year
        S = {**inside(a), **FR}; X[a] = {}
        for n, v in S.items(): X[a][n] = v[8:]; X[a]["1 yr change: " + n] = v[8:] - v[4:-4]
    names = list(X[3]); tt = np.array([T for T in R if T >= 7]); print(f"quarters {lab(tt[0])} to {lab(tt[-1])}, {len(tt)} (about {len(tt)//4} independent years), {len(names)} signals")
    for a, n in ((3, "city"), (0, "Manhattan"), (1, "Brooklyn"), (2, "other")): print(f"  {n:10s} spread by year end:", " ".join(f"{str(Q0+k//4)[2:]}:{np.exp(P[a][k]):.2f}" for k in range(3, NQ, 4)), f"| movement sd {np.nanstd(M[a][tt]):.3f}")
    # ---- 1 whole period: correlation with the movement that follows. Honest p: shift each signal around the circle of quarters, keep the best of ALL signals each time
    rng = np.random.default_rng(0); print("\nWHOLE PERIOD, rank correlation with the spread's movement over the next year (city; then in how many of the 3 areas the sign agrees)"); B = np.array([X[3][n][tt] for n in names]); good = np.isfinite(B).mean(1) > .9; rk = lambda v: (lambda r: (r - r.mean()) / r.std())(np.argsort(np.argsort(v)).astype(float)); Y = rk(M[3][tt])
    Bz = np.array([rk(np.where(np.isfinite(b), b, np.nanmedian(b))) for b in B]); c = Bz @ Y / len(Y); sh = [k for k in range(6, len(tt) - 5)]; nul = np.array([np.roll(Bz, k, 1) @ Y / len(Y) for k in sh]); p1 = (1 + (np.abs(nul) >= np.abs(c)).sum(0)) / (1 + len(sh)); pm = np.array([(1 + (np.abs(nul).max(1) >= abs(v)).sum()) / (1 + len(sh)) for v in c]); half = len(tt) // 2
    for j in np.argsort(-np.abs(c) * good)[:16]:
        cs = [spearmanr(X[a][names[j]][tt], M[a][tt], nan_policy="omit")[0] for a in range(3)]; h = [spearmanr(B[j][s], M[3][tt][s], nan_policy="omit")[0] for s in (slice(None, half), slice(half, None))]; print(f"  {names[j]:58s} {c[j]:+.2f}  p alone {p1[j]:.2f}, p as best of {good.sum()} {pm[j]:.2f} | first half {h[0]:+.2f}, second half {h[1]:+.2f} | areas {sum(np.sign(cs) == np.sign(c[j]))}/3 " + " ".join(f"{x:+.2f}" for x in cs))
    # ---- 2 real time forecasts
    def ols1(x, m, x0): x_ = x - x.mean(); s = (x_ ** 2).sum(); b = (x_ * (m - m.mean())).sum() / s if s > 1e-12 else 0; return m.mean() + b * np.clip(x0 - x.mean(), -2.5 * x.std(), 2.5 * x.std())
    def ridge(Z, m, z0, l): mu, s = Z.mean(0), np.where(Z.std(0) > 1e-9, Z.std(0), 1); U = (Z - mu) / s; b = np.linalg.solve(U.T @ U + l * len(U) * np.eye(U.shape[1]), U.T @ (m - m.mean())); return m.mean() + np.clip((z0 - mu) / s, -2.5, 2.5) @ b
    core = ["spread now (high = room to fall)", "1 yr change: site price level", "Manhattan premium, ordinary buildings", "1 yr change: ordinary building sales count", "1 yr change: NY expensive homes vs cheap homes", "1 yr change: 30 year mortgage rate", "corporate bond risk premium", "1 yr change: NY metro building permits"]
    def rows(a, T, win): return np.array([t for t in range(T - 4 - win + 1, T - 3) if t >= 7])
    def filled(a, t, ns): Z = np.array([[X[a][n][k] for n in ns] for k in t]); return np.where(np.isfinite(Z), Z, 0)
    for win in (20, 28):
        F = {}; Ts = [T for T in R if len(rows(3, T, win)) == win]; 
        for a in range(4):
            for T in Ts:
                tr = rows(a, T, win); m = np.array([np.log(sd(y[nxt(t, a) & (known < qe[T])])) - P[a][t] for t in tr]); ns = [n for n, g in zip(names, good) if g]; Z, z0 = filled(a, tr, ns), filled(a, [T], ns)[0]; ci = [ns.index(n) for n in core]; f = {"no change": 0., "back to the window's average": float(np.mean(P[a][tr]) - P[a][T]) , "spread now alone": ols1(Z[:, 0], m, z0[0])}
                uni = np.array([ols1(Z[:, j], m, z0[j]) for j in range(len(ns))]); f["average of all single signals"] = uni.mean(); mac = [j for j, n in enumerate(ns) if n.replace("1 yr change: ", "") in FR]; f["average, FRED signals only"] = uni[mac].mean(); f["average, in house signals only"] = np.delete(uni, mac).mean(); f["ridge, all signals"] = ridge(Z, m, z0, 3.); f["ridge, 8 chosen by reasoning"] = ridge(Z[:, ci], m, z0[ci], .5)
                cc = np.abs([np.corrcoef(Z[:, j], m)[0, 1] if Z[:, j].std() > 1e-9 else 0 for j in range(len(ns))]); top = np.argsort(-cc)[:3]; f["best 3 in the window"] = ridge(Z[:, top], m, z0[top], .3)
                if a < 3: ZP = np.concatenate([np.column_stack([filled(b, tr, core), np.tile(np.eye(3)[b], (win, 1))]) for b in range(3)]); mP = np.concatenate([np.log([sd(y[nxt(t, b) & (known < qe[T])]) for t in tr]) - P[b][tr] for b in range(3)]); f["ridge, 3 areas pooled"] = ridge(ZP, mP, np.r_[z0[ci], np.eye(3)[a]], .5)
                for n, v in f.items(): F.setdefault(n, {})[a, T] = v
        print(f"\nREAL TIME FORECASTS, {win//4} year windows, made {lab(Ts[0])} to {lab(Ts[-1])} ({len(Ts)} quarters)\n{'':36s}{'city: error, R2 vs no change, p, direction right, corr':>62s}   3 areas: error, R2, p, direction, corr")
        for n in F:
            s = ""
            for g in ((3,), (0, 1, 2)):
                ks = [(a, T) for a in g for T in Ts if (a, T) in F[n] and np.isfinite(M[a][T]) and np.isfinite(F[n][a, T])]
                if not ks: s += f"{'':>58s}"; continue
                act = np.array([M[a][T] for a, T in ks]); pr = np.array([F[n][k] for k in ks]); e, e0 = act - pr, act; d = np.array([np.mean([e0[i] ** 2 - e[i] ** 2 for i, k in enumerate(ks) if k[1] == T]) for T in sorted({k[1] for k in ks})]); u = d - d.mean(); v = (u @ u + 2 * sum((1 - l / 5) * (u[l:] @ u[:-l]) for l in range(1, 5))) / len(d); tv = d.mean() / np.sqrt(max(v, 1e-12) / len(d)); s += f"   {np.sqrt(np.mean(e**2)):.3f}  {1-np.mean(e**2)/np.mean(e0**2):+.2f}" + (f"  p {tdist.sf(tv, len(d)/4):.2f}  {np.mean(np.sign(pr) == np.sign(act)):.0%}  {np.corrcoef(pr, act)[0, 1]:+.2f}" if n != "no change" else f"{'':24s}") + "      "
            print(f"  {n:34s}{s}")
        if win == 20: keep = F; KT = Ts
    print("\ncity, forecast in real time against what happened (5 year window): quarter, spread then, predicted next year, actual next year"); [print("  ", lab(T), f"{np.exp(P[3][T]):.2f}", f"reversion {np.exp(P[3][T]+keep['spread now alone'][3, T]):.2f}", f"average of signals {np.exp(P[3][T]+keep['average of all single signals'][3, T]):.2f}", f"ridge 8 {np.exp(P[3][T]+keep['ridge, 8 chosen by reasoning'][3, T]):.2f}", f"actual {np.exp(P[3][T]+M[3][T]):.2f}") for T in KT[::2]]
    np.savez(K.CACHE / "err" / "spread.npz", P=np.array([P[a] for a in range(4)]), M=np.array([M[a] for a in range(4)]), X=np.array([X[3][n] for n in names]), names=names)
if __name__ == "__main__": main()
