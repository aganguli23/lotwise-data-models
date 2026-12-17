"""Round 3: the comp pool under a hard distance cap, then what is left in the error. Same tune and confirm periods."""
import multiprocessing as mp, pickle, sys
import numpy as np
from scipy.stats import wilcoxon
import core as K, grid as G, lab2 as L2, stage2 as S2
from core import A, CUT, LEAD, D, P, med
DES = dict(cap=3., lam=.5, lim=.3, fit="logic+data", l2=.003, k=dict(lo=4, hi=8, tau=.1))

def main():
    K.load(2010); H = pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb")); res = {}
    for n, po in (("box search + 5 km cut", {}), ("5 km, nearest first", dict(cap=5.)), ("5 km, every sale in it", dict(cap=5., full=True)), ("4 km, nearest first", dict(cap=4.)), ("6 km, nearest first", dict(cap=6.)), ("3 km, nearest first", dict(cap=3.))):
        K.POOL.clear(); K.POOL.update(po); Q = K.queries(); day = np.array([q["t"] + LEAD for q in Q]); known = np.array([max(q["t"] + LEAD, A["permit"][q["i"]]) for q in Q]); L2.Z["d"] = (Q, day, known, H); e, k, far, net = L2.run({**DES, "cap": po.get("cap", 5.)})
        res[n] = {q["i"]: (x, kk, f, q["yrs"], d, a) for q, x, kk, f, d, a in zip(Q, e, k, far, day, net) if np.isfinite(x)}
        if n == "3 km, nearest first": pickle.dump((Q, day, known), open(K.CACHE / "err" / "pool.pkl", "wb"))
    al = sorted({i for r in res.values() for i in r}); com = [i for i in al if all(i in r for r in res.values())]; print(f"COMP POOL ({len(com)} sites every pool can price, {len(al)} in all)")
    for n, r in res.items():
        x = np.array([r[i][0] for i in com]); d = np.array([r[i][4] for i in com]); t = d < K.TUNE_TO; mb = np.isin(A["boro"][com], ["Manhattan", "Brooklyn"]); f = lambda z: f"{med(x[z]):.1f} {np.abs(x[z]).mean():.4f}"; allx = np.array([v[0] for v in r.values()])
        print(f"  {n:26s} tune {f(t)} | confirm {f(~t)} | MN+BK {f(mb)} | prices {len(r)/len(al):.1%} (all of them: {med(allx):.1f} {np.abs(allx).mean():.4f}) | comps {np.mean([v[1] for v in r.values()]):.1f}, farthest median {np.median([v[2] for v in r.values()]):.1f} km, beyond 2 yrs {np.mean([v[3] > 2 for v in r.values()]):.0%}, biggest adjustment typically {100*np.expm1(np.median([v[5] for v in r.values()])):.0f}%")

if __name__ == "__main__": main()
