"""Round 2: one choice at a time, tuned on 2016-18 and confirmed on 2019-20. Every fit uses only sales known before its year."""
import multiprocessing as mp, pickle
import numpy as np
from scipy.stats import wilcoxon
import core as K, grid as G
from core import A, CUT, LEAD, D, P, med
CU = K.YEARS; Z = {}

def run(c):
    """errors of one design on 2016 to 2020, how many comps it used, the farthest"""
    Q, day, known, H = Z["d"]; S = G.prep(Q, H[c.get("h", "CatBoost")], c["cap"], c["lam"], c["lim"]); e, n, far, net = (np.full(len(Q), np.nan) for _ in range(4))
    for lo, hi in zip(CU, CU[1:] + [CUT - LEAD]):
        tr = [S[a] for a in np.nonzero((known < lo - LEAD) & (day >= D(2012, 1, 1)))[0]]; m = G.logic_only(tr) if c["fit"] == "logic" else G.fit(tr, c["l2"], prior=c["fit"] == "logic+data", signs=c["fit"] != "free")
        for a in np.nonzero((day >= lo) & (day < hi))[0]:
            q = S[a]
            if len(q["c"]) < 4: continue
            o, w = G.choose(q, m, **c["k"]); e[a] = w @ q["y"][o] - q["a"]; n[a] = len(o); far[a] = q["X"][o, 0].max(); net[a] = np.abs(q["adj"][o]).max()
    return e, n, far, net

BASE = dict(cap=5., lam=.5, lim=.4, fit="logic+data", l2=.01, k=dict(lo=5, hi=5))
def main():
    Q, day, known = G.data(); Z["d"] = (Q, day, known, pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb"))); tune, conf = (day >= CU[0]) & (day < K.TUNE_TO), (day >= K.TUNE_TO) & (day < CUT - LEAD); mb = np.isin(A["boro"][[q["i"] for q in Q]], ["Manhattan", "Brooklyn"])
    def sweep(title, opts):
        with mp.get_context("fork").Pool(12) as p: R = p.map(run, [{**BASE, **o} for _, o in opts], chunksize=1)
        print("\n" + title); ok = np.all([np.isfinite(r[0]) for r in R], 0); ref = np.abs(R[0][0])
        for (n, _), (e, k, far, net) in zip(opts, R):
            f = lambda z: f"{med(e[z & ok]):.1f} {np.abs(e[z & ok]).mean():.4f}"; s = (tune | conf) & ok; print(f"  {n:38s} tune {f(tune)} | confirm {f(conf)} | MN+BK {f(s & mb)} | comps {np.nanmean(k[s]):.1f}, farthest {np.median(far[s]):.1f} km, priced {np.isfinite(e[tune | conf]).mean():.1%}, p vs first {wilcoxon(np.abs(e[s]), ref[s]).pvalue if n != opts[0][0] else 1:.2g}")
    sweep("WEIGHTS", [("regression alone, from zero", dict(fit="free", l2=.01)), ("appraisal logic alone", dict(fit="logic")), *[(f"logic + data, pull {l}", dict(l2=l)) for l in (.001, .003, .01, .03, .1)]])
    sweep("COMP ADJUSTMENT (share of the fundamentals gap, most a comp can move)", [(f"{int(a*100)}%, limit {'none' if not l else f'{100*np.expm1(l):.0f}%'}", dict(lam=a, lim=l)) for a, l in ((0, .4), (.25, .22), (.25, .4), (.5, .22), (.5, .4), (.5, None), (.75, .22), (.75, .4), (.75, .6), (1., .4), (1., None))])
    sweep("DISTANCE CAP", [(f"{c} km", dict(cap=c)) for c in (99, 10, 8, 6, 5, 4, 3, 2)])
    sweep("HOW MANY COMPS", [("always 5", {}), *[(f"always {k}", dict(k=dict(lo=k, hi=k))) for k in (4, 6, 8)], *[(f"4 to 8, at least {int(t*100)}% of best", dict(k=dict(lo=4, hi=8, tau=t))) for t in (.1, .2, .3, .4, .5, .6, .7)]])

if __name__ == "__main__": main()
