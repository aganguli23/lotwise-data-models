"""Round 5: should a comp move further when the evidence about the site is stronger? Each idea has an appraisal reason and must help in both periods."""
import pickle
import multiprocessing as mp
import numpy as np
from scipy.stats import wilcoxon
import core as K, grid as G, lab3 as L3, stage2 as S2
from core import A, CUT, LEAD, D, med
W = {}
def run(c):
    Q, day, known, H = W["d"]; lamf, des = c; S = []
    for q in Q: S.append(G.prep([q], H, des["cap"], lamf(q["i"], q["t"]) if callable(lamf) else lamf, des["lim"])[0])
    e = np.full(len(Q), np.nan); cu = K.YEARS
    for lo, hi in zip(cu, cu[1:] + [CUT - LEAD]):
        m = G.fit([S[a] for a in np.nonzero((known < lo - LEAD) & (day >= D(2012, 1, 1)))[0]], des["l2"])
        for a in np.nonzero((day >= lo) & (day < hi))[0]: e[a] = G.value(S[a], m, **des["k"]) - S[a]["a"]
    return e
def main():
    K.load(2010); Q, day, known = pickle.load(open(K.CACHE / "err" / "pool.pkl", "rb")); H = pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb"))["CatBoost"]; W["d"] = (Q, day, known, H)
    recent = {q["i"]: (lambda x: bool(x and q["t"] - x[0] < 5 * 365))(S2.own_last(q["i"], q["t"])) for q in Q}; mn = A["boro"] == "Manhattan"; built = np.isfinite(A["asis"]) & (A["ratio"] > .25)
    O = [("half for every site (round 4)", .5, {}), ("more if the lot itself sold in 5 years: .8 vs .5", lambda i, t: .8 if recent[i] else .5, {}), ("more if the lot itself sold in 5 years: .7 vs .5", lambda i, t: .7 if recent[i] else .5, {}), ("more with a real building on it: .65 vs .5", lambda i, t: .65 if built[i] else .5, {}), ("less with a building: .4 vs .6", lambda i, t: .4 if built[i] else .6, {}),
         ("Manhattan .75, others .5", lambda i, t: .75 if mn[i] else .5, {}), ("Manhattan .25, others .5", lambda i, t: .25 if mn[i] else .5, {}), (".4 for every site", .4, {}), (".6 for every site", .6, {}), ("limit 25%", .5, dict(lim=.22)), ("limit 49%", .5, dict(lim=.4)), ("pull to logic .01", .5, dict(l2=.01)), ("pull to logic .001", .5, dict(l2=.001)), ("5 to 8 comps", .5, dict(k=dict(lo=5, hi=8, tau=.1))), ("4 to 8, 5% of best", .5, dict(k=dict(lo=4, hi=8, tau=.05))), ("4 to 8, 15% of best", .5, dict(k=dict(lo=4, hi=8, tau=.15)))]
    with mp.get_context("fork").Pool(12) as p: pass
    from joblib import Parallel, delayed
    R = Parallel(8, prefer="threads")(delayed(run)((l, {**L3.DES, **d})) for _, l, d in O); b = A["boro"][[q["i"] for q in Q]]; tune, conf = (day >= K.YEARS[0]) & (day < K.TUNE_TO), (day >= K.TUNE_TO) & (day < CUT - LEAD); s = tune | conf; f = lambda e, z: f"{med(e[z]):.1f} {np.abs(e[z]).mean():.4f}"
    for (n, _, _), e in zip(O, R): print(f"  {n:50s} tune {f(e, tune)} | confirm {f(e, conf)} | MN+BK {f(e, s & np.isin(b, ['Manhattan', 'Brooklyn']))} | Manhattan {f(e, s & (b == 'Manhattan'))} p {wilcoxon(np.abs(e[s]), np.abs(R[0][s])).pvalue if e is not R[0] else 1:.2g}")
    from lotwise import db; db.pool = type(db.pool)(db.pool.conninfo, open=True, kwargs=db.pool.kwargs); pb = {r["sale_id"] for r in db.all("SELECT sale_id FROM dev_sites WHERE permit_before")}; z = np.array([str(A["id"][q["i"]]) in pb for q in Q]); e = R[0]
    for n, k in (("permit after the sale", ~z), ("permit only before the sale", z)): print(f"\n  {n}: n={(s & k).sum()} miss {f(e, s & k)} lean {100*np.expm1(np.median(e[s & k])):+.0f}%", end="")
    e, yrs = R[0], (day / 365.25 + 2000).astype(int); print("\nby year:", {int(y): round(med(e[s & (yrs == y)]), 1) for y in np.unique(yrs[s])})
if __name__ == "__main__": main()
