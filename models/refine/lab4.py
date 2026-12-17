"""Round 4: what still goes with the error, and whether an extra line on the adjustment grid fixes it. A factor counts only if it passes false
discovery control on 2016-18 AND points the same way on 2019-20. A fix counts only if it helps in both periods."""
import pickle
import numpy as np
from scipy.stats import spearmanr, wilcoxon
import core as K, grid as G, lab2 as L2, lab3 as L3, stage2 as S2
from core import A, CUT, LEAD, D, P, med

def fitted(des=L3.DES, upto=CUT - LEAD, start=2013):
    """out of sample value, comps and weights of every site from `start` on"""
    Q, day, known = pickle.load(open(K.CACHE / "err" / "pool.pkl", "rb")); H = pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb"))["CatBoost"]; S = G.prep(Q, H, des["cap"], des["lam"], des["lim"]); cu = [D(v, 1, 1) for v in range(start, 2021)]; R = {}
    for lo, hi in zip(cu, cu[1:] + [upto]):
        tr = [S[a] for a in np.nonzero((known < lo - LEAD) & (day >= D(2011, 1, 1)))[0]]; m = G.fit(tr, des["l2"])
        for a in np.nonzero((day >= lo) & (day < hi))[0]: q = S[a]; o, w = G.choose(q, m, **des["k"]); R[a] = (q, o, w, float(w @ q["y"][o]))
    return Q, day, known, H, R

def gaps(q, c, w, TR):
    """signed, weighted differences between the site and its comps (site minus comps): the possible lines of an adjustment grid"""
    i, t = q["i"], q["t"]; d = lambda k: float(A[k][i] - w @ A[k][c]); n = lambda k: (lambda v: float(w[v] @ (A[k][i] - A[k][c[v]]) / w[v].sum()) if np.isfinite(A[k][i]) and v.sum() > 1 else 0.)(np.isfinite(A[k][c]))
    lv = K.LV[t]; s = lv.get(A["nta"][i]); l = np.array([lv.get(x, np.nan) for x in A["nta"][c]]); ok = np.isfinite(l); age = float(w @ ((t - A["day"][c]) / 365.25)); g = np.where(np.isfinite(q["g"]), q["g"], 0)
    return {"fundamentals": None, "size": d("lbsf"), "lot size": d("lland"), "density": d("far"), "frontage": d("lfront"), "lots in the sale": float(min(A["lots"][i], 4) - w @ np.minimum(A["lots"][c], 4)), "neighborhood price level": float(w[ok] @ (s - l[ok]) / w[ok].sum()) if s is not None and ok.sum() > 1 else 0., "city valuation": n("lav"), "as-is building value": n("asis"), "floor area built": d("ratio"),
            "vacant land": float((A["cls"][i] == "vacant") - w @ (A["cls"][c] == "vacant")), "commercial overlay": d("overlay"), "special district": d("special"), "bonus density": d("far_up"), "foot traffic": d("lped"), "subway": d("subway") / 1000, "market trend x comp age": TR.get((A["boro"][i], t // 30), 0.) * age, "comp age": age}

def main():
    K.load(2010); K.POOL.update(cap=L3.DES["cap"]); K.queries(); Q, day, known, H, R = fitted(); ids = np.array(sorted(R)); TR = S2.trend_table([Q[a]["t"] for a in ids]); Y = np.array([R[a][0]["a"] for a in ids]); V = np.array([R[a][3] for a in ids]); r = Y - V; dd = day[ids]; tune, conf = (dd >= K.YEARS[0]) & (dd < K.TUNE_TO), dd >= K.TUNE_TO; mb = np.isin(A["boro"][[R[a][0]["i"] for a in ids]], ["Manhattan", "Brooklyn"])
    N, M = None, []; N2, X2 = None, []
    for a in ids:
        q, o, w, v = R[a]; g = gaps(q, q["c"][o], w, TR); g["fundamentals"] = float(w @ q["g"][o]); N = list(g); M.append([g[k] for k in N]); x = S2.site(q["i"], q["t"], q["c"][o], w, v, TR, K.LV[q["t"]]); N2 = list(x); X2.append([np.nan if x[k] is None else x[k] for k in N2])
    M, X2 = np.array(M, float), np.array(X2, float)
    print(f"now: tune {med(r[tune]):.1f} {np.abs(r[tune]).mean():.4f} | confirm {med(r[conf]):.1f} {np.abs(r[conf]).mean():.4f}")
    for title, names, X in (("GRID LINES, site minus comps", N, M), ("SITE FACTS", N2, X2)):
        a1, a2 = S2.audit(names, X[tune], r[tune], dd[tune]), S2.audit(names, X[conf], r[conf], dd[conf]); print(f"\n{title}: link with the error left (+ = we are too low when it is high). Tune years r, t, fdr | confirm years r, t")
        for j in np.argsort(-np.abs(a1[1])):
            if a1[2][j] < .10: print(f"  {names[j]:36s} {a1[0][j]:+.2f} t {a1[1][j]:+.1f} fdr {a1[2][j]:.0e} | {a2[0][j]:+.2f} t {a2[1][j]:+.1f}  {'HOLDS' if a1[0][j] * a2[0][j] > 0 and abs(a2[1][j]) > 1.7 else 'does not hold'}")
    print("\nSIZE OF THE ERROR goes with:", ", ".join(f"{n} {s:+.2f}" for n, s in sorted(((n, spearmanr(X2[tune | conf, j], np.abs(r[tune | conf]), nan_policy='omit')[0]) for j, n in enumerate(N2) if np.nanstd(X2[tune | conf, j]) > 0), key=lambda t: -abs(t[1]))[:10]))
    cl = A["cls"][[R[a][0]["i"] for a in ids]]; b = A["boro"][[R[a][0]["i"] for a in ids]]; s = tune | conf
    print("by class:", {str(c): (int((s & (cl == c)).sum()), round(med(r[s & (cl == c)]), 1), f"{100*np.expm1(np.median(-r[s & (cl == c)])):+.0f}%") for c in np.unique(cl) if (s & (cl == c)).sum() > 40}); print("by borough:", {str(c): (int((s & (b == c)).sum()), round(med(r[s & (b == c)]), 1), f"{100*np.expm1(np.median(-r[s & (b == c)])):+.0f}%") for c in np.unique(b)})
    pickle.dump(dict(ids=ids, N=N, M=M, N2=N2, X2=X2, r=r, dd=dd, known=known[ids], mb=mb), open(K.CACHE / "err" / "lab4.pkl", "wb"))
    # extra grid lines: a shared, ridge shrunk $ per unit of difference, learned on earlier years only
    cu = K.YEARS
    def grid(cols, lam):
        e = r.copy(); c = [N.index(k) for k in cols]; B = []
        for lo, hi in zip(cu, cu[1:] + [CUT - LEAD]):
            t, n = known[ids] < lo - LEAD, (dd >= lo) & (dd < hi); Z = np.clip(M[t][:, c], *np.quantile(M[t][:, c], [.02, .98], 0)); sd = Z.std(0); y = np.clip(r[t], -.8, .8); be = np.linalg.solve((Z / sd).T @ (Z / sd) / t.sum() + lam * np.eye(len(c)), (Z / sd).T @ y / t.sum()) / sd; e[n] = r[n] - np.clip(M[n][:, c], *np.quantile(M[t][:, c], [.02, .98], 0)) @ be; B.append(be * sd)
        return e, np.mean(B, 0)
    print("\nEXTRA GRID LINES (tune | confirm | MN+BK, p over both):")
    f = lambda e, z: f"{med(e[z]):.1f} {np.abs(e[z]).mean():.4f}"
    for nm, cols, lam in [*[(k, [k], .5) for k in N], ("lots + size", ["lots in the sale", "size"], .5), ("lots + valuation + as-is + built", ["lots in the sale", "city valuation", "as-is building value", "floor area built"], .5), ("lots + valuation + as-is + built + special", ["lots in the sale", "city valuation", "as-is building value", "floor area built", "special district"], .5), ("all lines", N, .5), ("all lines, more shrinkage", N, 2.)]:
        e, be = grid(cols, lam); print(f"  {nm:42s} {f(e, tune)} | {f(e, conf)} | {f(e, s & mb)} p {wilcoxon(np.abs(e[s]), np.abs(r[s])).pvalue:.2g}" + (f"  {be.round(3)}" if len(cols) < 6 else ""))

if __name__ == "__main__": main()
