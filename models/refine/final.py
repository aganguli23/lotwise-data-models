"""The locked comp grid against every method, all on the same pool (5 km hard cap) and all pricing by a weighted average of comps. 2021 to 2024."""
import json, pickle
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.linear_model import QuantileRegressor
import core as K, grid as G, lab3 as L3, stage1 as S1
from core import A, CUT, LEAD, D, P, WH, med

def main():
    K.load(2010); Q, day, known = pickle.load(open(K.CACHE / "err" / "pool.pkl", "rb")); h = pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb"))["CatBoost"]; d = L3.DES; S, S0 = G.prep(Q, h, d["cap"], d["lam"], d["lim"]), G.prep(Q, h, d["cap"], 0., d["lim"]); y = np.array([q["a"] for q in Q]); i = np.array([q["i"] for q in Q])
    for q in Q: g = np.abs(h[q["c"]] - h[q["i"]]); q["X"] = np.column_stack([q["X"][:, :G.F], np.where(np.isfinite(g), g, .35)]).astype(np.float32)
    S1.WH = HW = np.append(WH, 0.); cu = K.YEARS + [CUT]; E, W = {}, {}
    def put(n, a, v): E.setdefault(n, np.full(len(Q), np.nan))[a] = v - y[a]
    def pick(s, p, lo, hi, tau): o = np.argsort(-s, kind="stable"); w = np.exp((s[o] - s[o[0]]) / .6); k = min(lo, len(o)) if tau is None else int(np.clip((w >= tau).sum(), lo, hi)); o, w = o[:k], w[:k]; return float(w @ p[o] / w.sum())
    NEW = "NEW: logic + data weights, comps adjusted"
    for lo, hi in zip(cu, cu[1:] + [10 ** 9]):
        t = np.nonzero((known < lo - LEAD) & (day >= D(2012, 1, 1)))[0]; now = np.nonzero((day >= lo) & (day < hi))[0]; tr = [Q[a] for a in t if len(Q[a]["c"]) >= 5]
        m, m0, mf, lg, lg0 = G.fit([S[a] for a in t], d["l2"]), G.fit([S0[a] for a in t], d["l2"]), G.fit([S0[a] for a in t], .003, prior=False, signs=False), G.logic_only([S[a] for a in t]), G.logic_only([S0[a] for a in t])
        C = {"CatBoost picker": [S1.cat(tr, S1.CORE + [G.F], 0, seed=s)[0] for s in range(3)], "original hand-set + CatBoost (old design, 54 Xs)": [S1.cat(tr, S1.OLD58, 1, seed=s)[0] for s in range(3)]}
        for a in now:
            q, q0 = S[a], S0[a]; o, w = G.choose(q, m, **d["k"]); v = float(w @ q["y"][o]); put(NEW, a, v); W[a] = [np.sqrt(w @ (q["y"][o] - v) ** 2), w @ np.abs(q["g"][o]), len(o), q["X"][o, 0].max(), Q[a]["yrs"]]
            put("logic + data weights, no adjustment", a, G.value(q0, m0, **d["k"])); put("appraisal logic alone, comps adjusted", a, G.value(q, lg, **d["k"])); put("appraisal logic alone, no adjustment", a, G.value(q0, lg0, **d["k"])); put("regression alone, no adjustment", a, G.value(q0, mf, **d["k"]))
            s = Q[a]["X"] @ HW; put("original hand-set score", a, pick(s, Q[a]["y"], 4, 8, .1))
            for n, f in C.items(): z = [g_(Q[a]) for g_ in f]; put(n, a, np.mean([pick(x, Q[a]["y"], *((4, 8, .1) if "picker" in n else (5, 5, None))) for x in z]));
            put("CatBoost picker, comps adjusted", a, np.mean([pick(g_(Q[a]), S[a]["y"], 4, 8, .1) for g_ in C["CatBoost picker"]]))
    rg = np.random.default_rng(7); R = np.full((20, len(Q)), np.nan)
    for a in W: c = Q[a]["y"]; R[:, a] = [c[rg.choice(len(c), min(7, len(c)), replace=False)].mean() - y[a] for _ in range(20)]
    from lotwise import db; db.pool = type(db.pool)(db.pool.conninfo, open=True, kwargs=db.pool.kwargs); bef = {r["sale_id"] for r in db.all("SELECT sale_id FROM dev_sites WHERE permit_before")}; pb = np.array([str(x) in bef for x in A["id"][i]])
    va, te = (day >= cu[0]) & (day < CUT - LEAD), day >= CUT; b, pr = A["boro"][i], A["price"][i]; mb = np.isin(b, ["Manhattan", "Brooklyn"]); rs = np.random.default_rng(1)
    for title, m in (("PRE-TEST 2016 to 2020", va), ("TEST", te), ("TEST Manhattan + Brooklyn", te & mb), ("TEST Manhattan", te & (b == "Manhattan")), ("TEST Brooklyn", te & (b == "Brooklyn")), ("TEST other boroughs", te & ~mb), ("TEST vacant or garage", te & np.isin(A["cls"][i], ["vacant", "garage"])), ("TEST permit after the sale", te & ~pb), ("TEST permit only before the sale", te & pb), ("TEST 2021", te & (day < D(2022, 1, 1))), ("TEST 2022", (day >= D(2022, 1, 1)) & (day < D(2023, 1, 1))), ("TEST 2023", (day >= D(2023, 1, 1)) & (day < D(2024, 1, 1))), ("TEST 2024", day >= D(2024, 1, 1))):
        e0 = np.abs(E[NEW][m]); n = m.sum(); print(f"\n{title} n={n}")
        for k, e in sorted(E.items(), key=lambda t: np.abs(t[1][m]).mean()):
            e = e[m]; a = np.abs(e); ci = np.percentile([med(a[rs.integers(0, n, n)]) for _ in range(600)], [2.5, 97.5]); x = np.exp(e); print(f"  {k:50s} miss {med(e):.1f} [{ci[0]:.0f}-{ci[1]:.0f}] mean {a.mean():.4f} in25 {100*(np.expm1(a) <= .25).mean():.0f}% lean {100*np.expm1(np.median(e)):+.0f}% avg price {100*((x*pr[m]).sum()/pr[m].sum()-1):+.0f}%" + ("" if k == NEW else f" p {wilcoxon(a, e0).pvalue:.1g}"))
        r = np.abs(R[:, m]); print(f"  {'random nearby comps (7)':50s} miss {np.mean([med(x) for x in r]):.1f} mean {r.mean():.4f} p {wilcoxon(r.mean(0), e0).pvalue:.1g}")
    g = np.array([W.get(a, [np.nan] * 5) for a in range(len(Q))], float); ok = va & np.isfinite(g).all(1); qr = QuantileRegressor(quantile=.667, alpha=0, solver="highs").fit(g[ok, :2], np.abs(E[NEW][ok])); hw = np.clip(qr.predict(np.nan_to_num(g[:, :2])), .15, .9)
    print("\nRANGE", np.round([qr.intercept_, *qr.coef_], 3), {n: f"{100*np.mean(np.abs(E[NEW][m]) <= hw[m]):.0f}%" for n, m in (("pre-test", ok), ("test", te), ("test MN+BK", te & mb))}, f"typical half width {100*np.expm1(np.median(hw[te])):.0f}%"); print("test comps used:", {int(k): int((g[te, 2] == k).sum()) for k in range(4, 9)}, f"farthest comp median {np.median(g[te, 3]):.1f} km, max {g[te, 3].max():.1f}; went past 2 years {np.mean(g[te, 4] > 2):.0%}")
    json.dump({"range": [float(qr.intercept_), *map(float, qr.coef_)], "test": {"test_sales": int(te.sum()), "test_miss_pct": round(med(E[NEW][te]), 1), "test_miss_mn_bk_pct": round(med(E[NEW][te & mb]), 1), "random_nearby_miss_pct": round(float(np.mean([med(x[te]) for x in R])), 1)}}, open(K.CACHE / "err" / "locked.json", "w")); f = m; print("last fitted weights against the logic (per sd):", {n: (round(float(x * .6), 2), G.LOGIC[n]) for n, x in zip(G.GAPS, f_[2])}) if (f_ := G.fit([S[a] for a in np.nonzero(known < CUT - LEAD)[0]], d["l2"])) else None

if __name__ == "__main__": main()
