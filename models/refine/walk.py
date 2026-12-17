"""Does newer training data help? The locked design on the test sales, trained once (to the end of 2020) against retrained every year on every
sale known by then. The design itself is not changed here."""
import pickle
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
import core as K, grid as G, lab3 as L3, stage2 as S2
from core import A, CUT, LEAD, D, med
def main():
    K.load(2010); K.POOL.update(cap=L3.DES["cap"]); Q = K.queries(); day = np.array([q["t"] + LEAD for q in Q]); known = np.array([max(q["t"] + LEAD, A["permit"][q["i"]]) for q in Q]); TR = S2.trend_table([q["t"] for q in Q]); X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y = np.array([q["a"] for q in Q]); i = np.array([q["i"] for q in Q]); h0 = pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb"))["CatBoost"]; te = day >= CUT; d = L3.DES; E = {}
    for n, cu in (("trained once, to 2020", [CUT]), ("retrained every year", [CUT] + [D(v, 1, 1) for v in (2022, 2023, 2024)])):
        h = h0.copy(); pr = list(zip(cu, cu[1:] + [10 ** 9]))
        def one(lo, hi): b = (day >= lo) & (day < hi); t = known < lo - LEAD; return b, S2.Direct().fit(X[t], y[t]).predict(X[b])
        for b, v in Parallel(4, prefer="threads")(delayed(one)(*x) for x in pr): h[i[b]] = v
        S = G.prep(Q, h, d["cap"], d["lam"], d["lim"]); e = np.full(len(Q), np.nan)
        for lo, hi in pr:
            m = G.fit([S[a] for a in np.nonzero((known < lo - LEAD) & (day >= D(2012, 1, 1)))[0]], d["l2"])
            for a in np.nonzero((day >= lo) & (day < hi))[0]: e[a] = G.value(S[a], m, **d["k"]) - y[a]
        E[n] = e
    mb = np.isin(A["boro"][i], ["Manhattan", "Brooklyn"]); late = day >= D(2023, 1, 1); r = np.abs(E["trained once, to 2020"]); f = lambda e, z: f"{med(e[z]):.1f} {np.abs(e[z]).mean():.4f}"
    for n, e in E.items(): print(f"  {n:28s} all {te.sum()}: {f(e, te)} | 2023-24 sales {(te & late).sum()}: {f(e, te & late)} | MN+BK {f(e, te & mb)} p {wilcoxon(np.abs(e[te]), r[te]).pvalue if e is not E['trained once, to 2020'] else 1:.2g}")
    for s in (2011, 2013, 2015, 2017):
        S = G.prep(Q, h0, d["cap"], d["lam"], d["lim"]); m = G.fit([S[a] for a in np.nonzero((known < CUT - LEAD) & (day >= D(s, 1, 1)))[0]], d["l2"]); e = np.array([G.value(S[a], m, **d["k"]) - y[a] if te[a] else np.nan for a in range(len(Q))]); print(f"  weights learned from {s} on: {f(e, te)}")
if __name__ == "__main__": main()
