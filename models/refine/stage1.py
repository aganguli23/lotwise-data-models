"""Step 1, the comp picker. Every picker priced out of sample year by year (2014 on, each year by a model trained only on sales known 90 days
before it began). Writes .cache/err/stage1.npz for step 2. The test rows are stored but not shown here."""
import sys, pickle
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon
import core as K
from core import A, PAIR, P, CUT, LEAD, D, med, blend, WH
CORE = [P[k] for k in ("price_level_gap", "asis_gap", "lots_in_sale", "assess_gap", "permit_lag", "dist_km", "size_gap", "built_gap", "same_family", "years_before")]
OLD13 = [P[k] for k in ("dist_km", "years_before", "size_gap", "far_gap", "front_gap", "same_nta", "same_family", "price_level_gap", "subway_gap", "foot_gap", "permit_lag", "comp_vacant", "lots_in_sale")]
NOPC = [j for j, k in enumerate(PAIR) if not k.startswith("pc")]; ALL = list(range(len(PAIR))); OLD58 = OLD13 + [P["profile_gap"]] + [P[f"pc{j}"] for j in range(40)]
lab = lambda e: np.select([e < .1, e < .2, e < .35, e < .6], [4, 3, 2, 1], 0)

def flat(tr, cols):
    n = np.array([len(q["c"]) for q in tr]); return np.concatenate([q["X"][:, cols] for q in tr]).astype(float), np.concatenate([q["y"] for q in tr]), np.array([q["a"] for q in tr]), n

def cat(tr, cols, hand, seed=0, w=None, it=220):
    from catboost import CatBoostRanker, Pool
    X, y, a, n = flat(tr, cols); g = np.repeat(np.arange(len(tr)), n)
    b = np.concatenate([q["X"] @ WH for q in tr]) if hand else None
    m = CatBoostRanker(loss_function="YetiRank", iterations=it, depth=5, l2_leaf_reg=15, learning_rate=.05, random_seed=seed, verbose=0, thread_count=12)
    m.fit(Pool(X, lab(np.abs(y - a[g])), group_id=g, baseline=b, group_weight=None if w is None else w[g])); return (lambda q: (q["X"] @ WH if hand else 0) + m.predict(q["X"][:, cols])), m

def reg(tr, cols, hand, l2=1e-2):
    X, y, a, n = flat(tr, cols); mu, sd = X.mean(0), X.std(0); sd[sd < 1e-9] = 1; Z = (X - mu) / sd; H = np.concatenate([q["X"] @ WH for q in tr]) / .6 * hand; st, qi = np.r_[0, np.cumsum(n)[:-1]], np.repeat(np.arange(len(tr)), n)
    def f(b):
        s = H - Z @ b; e = np.exp(s - np.maximum.reduceat(s, st)[qi]); w = e / np.add.reduceat(e, st)[qi]; p = np.add.reduceat(w * y, st)
        return ((p - a) ** 2).mean() + l2 * (b ** 2).sum(), 2 * (-(w * (y - p[qi]) * (p - a)[qi]) @ Z) / len(tr) + 2 * l2 * b
    b = minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x; return (lambda q: .6 * ((q["X"] @ WH) / .6 * hand - ((q["X"][:, cols] - mu) / sd) @ b)), b

def main():
    K.load(2010); Q = K.queries(2012); day = np.array([q["t"] + LEAD for q in Q]); known = np.array([max(q["t"] + LEAD, A["permit"][q["i"]]) for q in Q])
    cuts = [D(y, 1, 1) for y in range(2014, 2025)] + [CUT]; nxt = cuts[1:] + [10 ** 9]; n = len(Q)
    V = {"random nearby": None, "hand-set": None, "regression, 13 old": ("reg", OLD13, 0, 2010), "regression, 10 core": ("reg", CORE, 0, 2010), "hand + regression, 10 core": ("reg", CORE, 1, 2010),
         "CatBoost, 10 core": ("cat", CORE, 0, 2010), "hand + CatBoost, 54 old": ("cat", OLD58, 1, 2010), "hand + CatBoost, 10 core": ("cat", CORE, 1, 2010),
         "hand + CatBoost, 21 no components": ("cat", NOPC, 1, 2010), "regression, 10 core, from 2016": ("reg", CORE, 0, 2016), "CatBoost, 10 core, from 2016": ("cat", CORE, 0, 2016), "regression, 21 no components": ("reg", NOPC, 0, 2010)}
    S = {k: [None] * n for k in V}; rg = np.random.default_rng(5)
    for a in range(n): S["hand-set"][a] = Q[a]["X"] @ WH; S["random nearby"][a] = rg.random((20, len(Q[a]["c"])))
    for lo, hi in zip(cuts, nxt):
        for nm, v in V.items():
            if v is None or (v[3] == 2016 and lo < D(2018, 1, 1)): continue
            tr = [Q[a] for a in np.nonzero((known < lo - LEAD) & (day >= D(v[3] + (2 if v[3] == 2010 else 0), 1, 1)))[0]]; w = None
            if v[0] == "catw": w = .5 ** ((lo - np.array([q["t"] for q in tr])) / (4 * 365.25))
            f = reg(tr, v[1], v[2])[0] if v[0] == "reg" else cat(tr, v[1], v[2], w=w)[0]
            for a in np.nonzero((day >= lo) & (day < hi))[0]: S[nm][a] = f(Q[a])
        print("year from", K.D0.fromordinal(K.D0.toordinal() + lo), "done", flush=True)
    pickle.dump({"i": np.array([q["i"] for q in Q]), "day": day, "S": S}, open(K.CACHE / "err" / "stage1.pkl", "wb"))
    va = np.nonzero((day >= D(2018, 1, 1)) & (day < CUT - LEAD))[0]; mb = np.isin(A["boro"][[Q[a]["i"] for a in va]], ["Manhattan", "Brooklyn"]); base = None
    print(f"\nVALIDATION 2018 to Sep 2024, n={len(va)} (MN+BK {mb.sum()}): typical miss, mean error, MN+BK miss, mean")
    E = {}
    for nm in V:
        if nm == "random nearby": E[nm] = np.array([[blend(Q[a], S[nm][a][r]) - Q[a]["a"] for a in va] for r in range(20)]); m = np.mean([med(x) for x in E[nm]]), np.abs(E[nm]).mean(), np.mean([med(x[mb]) for x in E[nm]]), np.abs(E[nm][:, mb]).mean(); print(f"  {nm:44s} {m[0]:.1f} {m[1]:.4f} | {m[2]:.1f} {m[3]:.4f}"); continue
        e = np.array([blend(Q[a], S[nm][a]) - Q[a]["a"] for a in va]); E[nm] = e; print(f"  {nm:44s} {med(e):.1f} {np.abs(e).mean():.4f} | {med(e[mb]):.1f} {np.abs(e[mb]).mean():.4f}" + (f"  p vs hand-set {wilcoxon(np.abs(e), np.abs(E['hand-set'])).pvalue:.1g}" if nm != "hand-set" else ""))
    print("\ncomps and weighting (mean error):")
    for nm in V:
        if nm != "random nearby": print(f"  {nm:36s}", " ".join(f"k{k}/t{t}: {np.mean([abs(blend(Q[a], S[nm][a], k, t) - Q[a]['a']) for a in va]):.4f}" for k in (5, 8, 12, 16) for t in (.6, 1.)))

if __name__ == "__main__": main()
