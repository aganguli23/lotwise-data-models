"""Should sites whose only permit came BEFORE the sale count? Pre-test years only. Priced with and without them as comps and training sales."""
import pickle, re
import numpy as np
from scipy.stats import wilcoxon
import core as K, grid as G, lab3 as L3, stage2 as S2
from core import A, CUT, LEAD, D, med
from lotwise import db
def main():
    K.load(2010); db.pool = type(db.pool)(db.pool.conninfo, open=True, kwargs=db.pool.kwargs); R = {r["sale_id"]: r for r in db.all("SELECT sale_id, permit_before b, permit_types t, sale_date - first_permit_date g FROM dev_sites")}; pb = np.array([bool(R[str(x)]["b"]) for x in A["id"]]); ty = np.array([R[str(x)]["t"] for x in A["id"]]); gap = np.array([R[str(x)]["g"] for x in A["id"]]); H0 = pickle.load(open(K.CACHE / "err" / "fund.pkl", "rb"))["CatBoost"]; d = L3.DES; E = {}; per = A["permit"].copy()
    for n, drop in (("all", np.zeros(len(pb), bool)), ("none before", pb), ("no new building filed before", pb & np.char.find(ty.astype(str), "NB").__ge__(0))):
        A["permit"] = np.where(drop, 10 ** 8, per); K.POOL.clear(); K.POOL.update(cap=d["cap"]); Q = [q for q in K.queries() if q["t"] + LEAD < CUT]; day = np.array([q["t"] + LEAD for q in Q]); kn = np.array([max(q["t"] + LEAD, per[q["i"]]) for q in Q]); i = np.array([q["i"] for q in Q]); S = G.prep(Q, H0, d["cap"], d["lam"], d["lim"])
        for lo, hi in zip(K.YEARS, K.YEARS[1:] + [CUT - LEAD]):
            m = G.fit([S[a] for a in np.nonzero((kn < lo - LEAD) & (day >= D(2012, 1, 1)) & ~drop[i])[0]], d["l2"])
            for a in np.nonzero((day >= lo) & (day < hi))[0]: E.setdefault(n, {})[Q[a]["i"]] = G.value(S[a], m, **d["k"]) - Q[a]["a"]
    A["permit"] = per; I = [i for i in E["all"] if all(i in e for e in E.values())]; z = pb[I]; mb = np.isin(A["boro"][I], ["Manhattan", "Brooklyn"]); e0 = np.array([E["all"][i] for i in I]); f = lambda e, k: f"{med(e[k]):.1f} {np.abs(e[k]).mean():.4f}"
    for n in E: e = np.array([E[n][i] for i in I]); print(f"  comps and training: {n:30s} pricing normal sites n={(~z).sum()}: {f(e, ~z)} p {wilcoxon(np.abs(e[~z]), np.abs(e0[~z])).pvalue if n != 'all' else 1:.2g} | MN+BK {f(e, ~z & mb)} | pricing early permit sites n={z.sum()}: {f(e, z)} lean {100*np.expm1(np.median(e[z])):+.0f}%")
    nb = np.char.find(ty[I].astype(str), "NB") >= 0; g = gap[I]
    for n, k in (("demolition only, filed before", z & ~nb), ("new building filed before", z & nb), ("  filed under 6 months before", z & (g <= 182)), ("  6 to 12 months", z & (g > 182) & (g <= 365)), ("  1 to 2 years", z & (g > 365))): print(f"  {n:34s} n={k.sum():4d} miss {f(e0, k)} we are {100*np.expm1(np.median(e0[k])):+.0f}%")
if __name__ == "__main__": main()
