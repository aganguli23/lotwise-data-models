"""Step 2, the site adjustment: learn log(actual / comps value) from facts about the site the comp average cannot carry. Factors are audited
(rank correlation with the error by quarter, false discovery control, overlap), the design is chosen on rolling validation years.
  stage2.py          audit + validation only
  stage2.py test     also the Dec 2024+ test sales, once"""
import pickle, sys
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr, t as tdist, wilcoxon
from sklearn.covariance import LedoitWolf
import core as K
from core import A, CLASSES, CUT, LEAD, D, P, med, WH
K_, TEMP = 12, .6

def own_last(i, t):
    x = [z for z in A["own"].get(str(A["bbl"][i]), []) if z[0] < t]; return max(x) if x else None

def trend_table(ts):
    """borough price trend per year over the 2 years before each month, neighborhood fixed effects, shrunk by its standard error"""
    out = {}; nta = np.unique(A["nta"], return_inverse=True)[1]
    for b in np.unique(A["boro"]):
        for mo in sorted({t // 30 for t in ts}):
            d = mo * 30; s = np.nonzero((A["boro"] == b) & (A["day"] < d) & (A["day"] >= d - 730) & (A["permit"] < d))[0]
            if len(s) < 30: out[b, mo] = 0.; continue
            g, n = nta[s], np.bincount(nta[s]); dm = lambda v: v - (np.bincount(g, v) / np.maximum(n, 1))[g]; x, y = dm(A["day"][s] / 365.25), dm(A["y"][s]); sxx = x @ x
            if sxx < 1: out[b, mo] = 0.; continue
            m = x @ y / sxx; se2 = ((y - m * x) ** 2).sum() / max(len(s) - (n > 0).sum() - 1, 1) / sxx; out[b, mo] = float(m * .08 ** 2 / (.08 ** 2 + se2))
    return out

def weights(s, k=K_, temp=TEMP):
    o = np.argsort(-s, kind="stable")[:k]; w = np.exp((s[o] - s[o].max()) / temp); return o, w / w.sum()

def site(i, t, c, w, p, TR, lv):
    """facts about site i on day t, against its comps c (weights w) and their value p (log $/BSF)"""
    m = lambda k: float(w @ A[k][c]); f = lambda a, b: float(a) - b if np.isfinite(a) else np.nan  # noqa: E731
    ra = A["y"][c] - A["lav"][c]; ok = np.isfinite(ra); last = own_last(i, t); z = A["asis"][c]; za = np.isfinite(z); cl = A["cls"][i]; s = lv.get(A["nta"][i])
    return {"as-is building value vs comps value": f(A["asis"][i], p), "city value vs comps value": f(A["lav"][i], p), "city value x comps' price ratio": float(np.median(ra[ok]) + A["lav"][i] - p) if ok.sum() >= 4 and np.isfinite(A["lav"][i]) else np.nan,
            "as-is building value vs comps'": float(A["asis"][i] - (w[za] @ z[za]) / w[za].sum()) if za.sum() >= 3 and np.isfinite(A["asis"][i]) else np.nan, "built ratio": A["ratio"][i], "built ratio vs comps": A["ratio"][i] - m("ratio"),
            "size": A["lbsf"][i], "size vs comps": A["lbsf"][i] - m("lbsf"), "density vs comps": A["far"][i] - m("far"), "density": min(A["far"][i], 12), "frontage vs comps": A["lfront"][i] - m("lfront"), "lots in sale": min(A["lots"][i], 5),
            "bonus density available": A["far_up"][i], "bonus density vs comps": A["far_up"][i] - m("far_up"), "commercial overlay": A["overlay"][i] - m("overlay"), "special district": A["special"][i] - m("special"), "split zone": A["split"][i],
            "own last sale vs comps value": last[1] and float(np.log(last[1] / A["bsf"][i]) - p) if last else np.nan, "years since own last sale": (t - last[0]) / 365.25 if last else np.nan, "neighborhood level vs comps value": s - p if s is not None else np.nan,
            "comps value": p, "comps disagree": float(np.sqrt(w @ (A["y"][c] - p) ** 2)), "distance to comps": float(w @ K.km(i, c)), "age of comps": float(w @ ((t - A["day"][c]) / 365.25)), "share of comps in same class": float(w @ (A["cls"][c] == cl)), "comps that were vacant": float((cl == "vacant") - w @ (A["cls"][c] == "vacant")),
            "price trend x comp age": TR.get((A["boro"][i], t // 30), 0.) * float(w @ ((t - A["day"][c]) / 365.25)), "subway vs comps": (A["subway"][i] - m("subway")) / 1000, "foot traffic vs comps": A["lped"][i] - m("lped"), "building age": (2000 + t / 365.25 - A["built"][i]) if A["built"][i] else np.nan,
            "homes on the lot": min(A["units"][i], 40), "land share of city value": A["fmv_land"][i] / max(A["fmv_land"][i], A["fmv"][i] * .45, 1) if A["fmv"][i] else np.nan, "owner is a company": float(A["owner"][i] == "company"), "owner is a nonprofit": float(A["owner"][i] == "nonprofit"),
            **{f"class {x}": float(cl == x) for x in CLASSES[:9]}, **{f"in {b}": float(A["boro"][i] == b) for b in ("Manhattan", "Brooklyn", "Queens", "Bronx")}}

def frame(Q, S, TR=None):
    ids = [a for a in range(len(Q)) if S[a] is not None]; TR = TR or trend_table([Q[a]["t"] for a in ids]); X, p, act = [], [], []
    for a in ids:
        q = Q[a]; o, w = weights(S[a]); v = float(w @ q["y"][o]); X.append(site(q["i"], q["t"], q["c"][o], w, v, TR, K.LV[q["t"]])); p.append(v); act.append(q["a"])
    names = list(X[0]); return np.array(ids), names, np.array([[x[k] if x[k] is not None else np.nan for k in names] for x in X], float), np.array(p), np.array(act)

class Lines:
    """straight lines (deg 1) or with squares, on clipped standardized factors + missing flags. The factor covariance is shrunk (Ledoit-Wolf), so overlapping
    factors share weight instead of fighting; errors are clipped so a few odd sales cannot steer it"""
    def __init__(s, deg=1): s.deg = deg
    def T(s, X):
        na = ~np.isfinite(X) | s.gone; z = np.where(na, 0, (np.clip(X, s.lo, s.hi) - s.mu) / s.sd); return np.hstack([z, na[:, s.flag]] + ([z ** 2 - 1] if s.deg > 1 else []))
    def fit(s, X, r):
        s.lo, s.hi = np.nanquantile(X, .02, 0), np.nanquantile(X, .98, 0); V = np.clip(X, s.lo, s.hi); s.mu, s.sd = np.nanmean(V, 0), np.nanstd(V, 0); s.gone = ~np.isfinite(s.mu) | ~(s.sd > 1e-6); s.sd = np.where(s.gone, 1, s.sd); s.mu = np.where(s.gone, 0, s.mu)
        s.flag = (~np.isfinite(X)).mean(0) > .03; Z = s.T(X); y = np.clip(r, -1.2, 1.2); s.m = Z.mean(0); C = LedoitWolf().fit(Z).covariance_ + 1e-6 * np.eye(Z.shape[1]); s.b0 = float(np.median(y)); s.b = np.linalg.solve(C + .02 * np.eye(len(C)), ((Z - s.m) * (y - y.mean())[:, None]).mean(0)); return s
    def predict(s, X): return s.b0 + (s.T(X) - s.m) @ s.b

class Trees:
    def __init__(s, seeds=4, it=300): s.n, s.it = seeds, it
    def fit(s, X, r):
        from catboost import CatBoostRegressor
        s.ms = [CatBoostRegressor(loss_function="MAE", iterations=s.it, depth=4, learning_rate=.04, l2_leaf_reg=20, random_seed=k, verbose=0, thread_count=3).fit(X, r) for k in range(s.n)]; return s
    def predict(s, X): return np.mean([m.predict(X) for m in s.ms], 0)

class Both:
    def fit(s, X, r): s.a, s.b = Lines().fit(X, r), Trees().fit(X, r); return s
    def predict(s, X): return (s.a.predict(X) + s.b.predict(X)) / 2

DIRECT = ["lat", "lon", "day", "lbsf", "lland", "lfront", "far", "far_up", "ratio", "asis", "lav", "lots", "subway", "lped", "overlay", "special", "units", "built"]
def direct_x(i, t, lv, TR):
    """facts for the direct model: the site alone, no comps"""
    last = own_last(i, t); return [t if k == "day" else A[k][i] for k in DIRECT] + [lv.get(A["nta"][i], np.nan), np.log(last[1] / A["bsf"][i]) if last else np.nan, (t - last[0]) / 365.25 if last else np.nan, TR.get((A["boro"][i], t // 30), 0.)] + [float(A["cls"][i] == x) for x in CLASSES[:9]] + [float(A["boro"][i] == b) for b in ("Manhattan", "Brooklyn", "Queens", "Bronx")] + list(A["pc"][i][:28])

SEEDS = 3                                                        # the same model with 3 random seeds, averaged. 30 was tried on 2026-12-16: steadier scores, no better prices
class Direct(Trees):
    def fit(s, X, y):
        from catboost import CatBoostRegressor
        import hashlib, os, pickle                                # fitted models are kept by their exact data, so the test and the install do not train them twice
        d = K.CACHE / "err" / "site_models"; d.mkdir(exist_ok=True); f = d / (hashlib.md5(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes()).hexdigest() + f"_{SEEDS}.pkl")
        if f.exists(): s.ms = pickle.load(open(f, "rb")); return s
        s.ms = [CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=3).fit(X, y) for k in range(SEEDS)]; pickle.dump(s.ms, open(f"{f}.part{os.getpid()}", "wb")); os.replace(f"{f}.part{os.getpid()}", f); return s

def audit(names, X, r, day):
    q = day // 91; u = [x for x in np.unique(q) if (q == x).sum() >= 25]; Y = np.array([[spearmanr(X[q == x, j], r[q == x], nan_policy="omit")[0] if np.isfinite(X[q == x, j]).sum() > 12 and np.nanstd(X[q == x, j]) > 0 else np.nan for j in range(len(names))] for x in u], float)
    n = np.isfinite(Y).sum(0); m = np.nanmean(Y, 0); tt = m / (np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 2))); pv = np.where(n > 5, 2 * tdist.sf(np.abs(tt), np.maximum(n - 1, 1)), 1); pv = np.where(np.isfinite(pv), pv, 1)
    o = np.argsort(pv); fd = np.empty(len(pv)); mm = 1.
    for k in range(len(pv) - 1, -1, -1): mm = min(mm, pv[o[k]] * len(pv) / (k + 1)); fd[o[k]] = mm
    return m, tt, fd, np.nanmean(np.sign(Y) == np.sign(m), 0)

def main():
    K.load(2010); Q = K.queries(2012); S = pickle.load(open(K.CACHE / "err" / "stage1.pkl", "rb"))["S"]; day = np.array([q["t"] + LEAD for q in Q]); known = np.array([max(q["t"] + LEAD, A["permit"][q["i"]]) for q in Q]); TR = trend_table([q["t"] for q in Q]); test = "test" in sys.argv
    B = {"regression 10": S["regression, 10 core"], "CatBoost 10": S["CatBoost, 10 core"], "hand + CatBoost 54": S["hand + CatBoost, 54 old"], "hand-set": [s if S["regression, 10 core"][a] is not None else None for a, s in enumerate(S["hand-set"])]}
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9); sc = lambda s: s  # noqa: E731
    B["regression 10 + CatBoost 10"] = [None if a is None else (a + b) / 2 for a, b in zip(S["regression, 10 core"], S["CatBoost, 10 core"])]
    F = {k: frame(Q, s, TR) for k, s in B.items()}; ids, names, X, p, act = F["regression 10"]; d, kn = day[ids], known[ids]; pre = (d < CUT - LEAD) & (kn < CUT - LEAD); va = (d >= D(2018, 1, 1)) & (d < CUT - LEAD); te = d >= CUT; mb = np.isin(A["boro"][[Q[a]["i"] for a in ids]], ["Manhattan", "Brooklyn"])
    m, tt, fd, st = audit(names, X[pre], (act - p)[pre], d[pre]); good = [j for j in range(len(names)) if fd[j] < .05]
    print("SITE FACTORS against the error left by the comps (+ = comps value too low when high): rank correlation, t over quarters, false discovery rate, same sign")
    for j in np.argsort(-np.abs(tt)): 
        if fd[j] < .05: print(f"  {names[j]:36s} {m[j]:+.3f}  t {tt[j]:+5.1f}  fdr {fd[j]:.0e}  {st[j]:.0%}")
    print("  no reliable link:", ", ".join(names[j] for j in range(len(names)) if fd[j] >= .05))
    V = np.where(np.isfinite(X[pre]), X[pre], np.nanmean(X[pre], 0)); V = V[:, V.std(0) > 1e-9]; C = np.corrcoef(V.T); vn = [n for n, s in zip(names, np.nanstd(X[pre], 0)) if s > 1e-9]; vif = np.diag(np.linalg.pinv(C)); print("  overlap (VIF):", ", ".join(f"{vn[j]} {vif[j]:.1f}" for j in np.argsort(-vif)[:8]))
    cuts = [D(y, 1, 1) for y in range(2018, 2025)]; nxt = cuts[1:] + [CUT - LEAD]
    def roll(key, cols, mk):
        _, _, X_, p_, act_ = F[key]; r = act_ - p_; e = np.full(len(r), np.nan)
        for lo, hi in zip(cuts, nxt): tr, b = kn < lo - LEAD, (d >= lo) & (d < hi); e[b] = r[b] - mk().fit(X_[np.ix_(tr, cols)], r[tr]).predict(X_[np.ix_(b, cols)])
        return e
    al = list(range(len(names))); jobs = [(f"{k}: no step 2", k, None, None) for k in F] + [(f"{k}: both, reliable factors", k, good, Both) for k in F] + [("regression 10: lines, all", "regression 10", al, Lines), ("regression 10: lines, reliable", "regression 10", good, Lines), ("regression 10: lines + squares, reliable", "regression 10", good, lambda: Lines(2)),
        ("regression 10: trees, all", "regression 10", al, Trees), ("regression 10: trees, reliable", "regression 10", good, Trees), ("regression 10: both, all", "regression 10", al, Both)]
    R = Parallel(5, prefer="threads")(delayed(lambda n, k, c, mk: (n, (F[k][4] - F[k][3]) if c is None else roll(k, c, mk)))(*j) for j in jobs)
    print(f"\nVALIDATION n={va.sum()} (MN+BK {(va & mb).sum()}): typical miss, mean error | MN+BK")
    for n, e in R: print(f"  {n:46s} {med(e[va]):.1f} {np.abs(e[va]).mean():.4f} | {med(e[va & mb]):.1f} {np.abs(e[va & mb]).mean():.4f}")
    DX = np.array([direct_x(Q[a]["i"], Q[a]["t"], K.LV[Q[a]["t"]], TR) for a in ids], float); h = np.full(len(ids), np.nan); allcuts = [D(y, 1, 1) for y in range(2014, 2025)]
    def one(lo, hi): tr, b = kn < lo - LEAD, (d >= lo) & (d < hi); return b, Direct().fit(DX[tr], act[tr]).predict(DX[b])
    # the direct model is trained from the first sales on, so it needs rows before 2014 too
    ids0 = np.arange(len(Q)); X0 = np.array([direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y0 = np.array([q["a"] for q in Q]); k0 = known
    def one(lo, hi): b = (d >= lo) & (d < hi); return b, Direct().fit(X0[k0 < lo - LEAD], y0[k0 < lo - LEAD]).predict(DX[b])  # noqa: F811
    for b, v_ in Parallel(4, prefer="threads")(delayed(one)(a, b) for a, b in zip(allcuts, allcuts[1:] + [CUT - LEAD])): h[b] = v_
    show = lambda n, e: print(f"  {n:46s} {med(e[va]):.1f} {np.abs(e[va]).mean():.4f} | {med(e[va & mb]):.1f} {np.abs(e[va & mb]).mean():.4f}")  # noqa: E731
    print("\nDIRECT MODEL"); ed = act - h; show("direct alone", ed); RR = dict(R)
    for k in ("regression 10: no step 2", "regression 10: both, all", "regression 10: trees, all", "regression 10: lines, all"):
        for a in (.3, .5, .7): show(f"{k} x {1-a:.1f} + direct x {a}", (1 - a) * RR[k] + a * ed)
    c = np.corrcoef(RR["regression 10: both, all"][va], ed[va])[0, 1]; print(f"  correlation of the two models' errors {c:.2f}")
    pickle.dump({"names": names, "good": good, "val": {n: e for n, e in R}}, open(K.CACHE / "err" / "stage2.pkl", "wb"))

if __name__ == "__main__": main()
