"""Follow up to split.py: which part goes stale when everything is frozen on March 1, 2020, and the edge split for the installed, yearly version."""
import test as CT                                  # before chain, which puts models/areas (with its own test.py) first on the path
import split as SP
from split import *
def main():
    Q, i, day, known, ar = sites(2010); SP.F0 = dict(day=day, known=known, ar=ar, i=i); E = K.CACHE / "err"; cut = D(2020, 3, 1); t = day >= cut; z = np.load(E / f"split_{cut}.npz"); inst = np.load(E / "chain_err.npy"); hY = pickle.load(open(OUT, "rb"))["H"]["CatBoost"]
    TR = S2.trend_table([q["t"] for q in Q]); FX = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y = np.array([q["a"] for q in Q]); tr = known < cut - LEAD; hF = hY.copy(); hF[i[t]] = LEARN["CatBoost"]().fit(FX[tr], y[tr]).predict(FX[t]); hL = hY.copy(); tl = tr & (day < D(2019, 1, 1)); hL[i[t]] = LEARN["CatBoost"]().fit(FX[tl], y[tl]).predict(FX[t])
    sale = {"val": ("sale",), "adj": "fund", "l2": 1e-2, "area": 3e-2}; m4 = day >= CUT
    def own(h, lab): print(f"  fundamentals alone, {lab:34s} {g_((h[i]-y)[m4]):.1f}% {mae((h[i]-y)[m4]):.4f}, lean {100*np.expm1(np.median((h[i]-y)[m4])):+.0f}%")
    print("on 2021 to 2024"); own(hY, "retrained yearly"); own(hF, "frozen March 2020"); print(f"  installed, all parts yearly: {g_(inst[m4]):.1f}% {mae(inst[m4]):.4f}; everything frozen: {g_(z['e2010'][m4]):.1f}% {mae(z['e2010'][m4]):.4f}")
    for lab, h, day0 in (("fundamentals yearly, the rest frozen", hY, 0), ("everything frozen March 2020", hF, 0)):
        F.clear(); F.update(SP.F0); F.update(h=h); F.update(flat(Q, i, h)); ok = np.isfinite(h[i]) & (F["n"] >= 4); T, N = np.nonzero(ok & tr & (day >= D(2012, 1, 1)))[0], np.nonzero(t & (F["n"] >= 4))[0]; q = scores(T, N)
        for dn, c in (("installed design", CT.LOCK), ("design chosen here", sale)): e = np.full(len(day), np.nan); e[N] = value_(N, q, train(T, q, c))[:, 0]; d = np.abs(e[m4]) - np.abs(inst[m4]); print(f"  {lab}, {dn}: {g_(e[m4]):.1f}% {mae(e[m4]):.4f}  p against installed {wilcoxon(d[np.abs(d) > 1e-12]).pvalue:.3f}", flush=True)
    # the installed version's edge, yearly
    F.clear(); F.update(SP.F0); F.update(h=hY); F.update(flat(Q, i, hY)); r, c = simple_rules(Q, i, day >= D(2016, 1, 1)); ys = range(2016, 2025); e = CT.errs(ys, build(ys))[0][:, 0]; F["X"][:, NEAR] = 0; far = CT.errs(ys, build(ys))[0][:, 0]
    print("\nINSTALLED VERSION"); [edge(n, r, c, e, far, m) for n, m in (("test 2021 to 2024", m4), ("2016 to 2020", (day >= D(2016, 1, 1)) & ~m4), ("since March 2020", t), ("all 2016 to 2024", day >= D(2016, 1, 1)))]
    p = np.load(E / "live_err.npy"); print("\nrule based version on the same 2021 to 2024 sales:"); edge("rule based (model first not run)", r, c, p, far, m4)
if __name__ == "__main__": main()
