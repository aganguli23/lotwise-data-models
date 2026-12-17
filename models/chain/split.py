"""One regime aware split instead of yearly retraining, with data from 2010 or from 2016 (2026-12-14).
Split: March 1, 2020. Before it: recovery, the 2014 to 2015 land boom, 421-a lapsing (2016) and returning (2017), cooling, the 2019 rent law. After it: the
pandemic, the cheap money rebound, the 2022 rate hikes, the end of 421-a and 485-x. Sensitivity: June 15, 2019 (rent law).
Each version: every part learns only from sales from its start year whose permit was known 90 days before the split, the design is chosen by rolling years
inside that window (same 72 designs, simplest within 0.5% of the best), then everything is frozen and values every sale after the split. Comps stay current.
Then: how much of the edge over 5 random nearby comps comes from simply using the 8 closest, and how much from the model."""
from scipy.stats import wilcoxon
from chain import *
import chain as CH
REC_YEARS = (3, 3, 2); NEAR = [SIM.index(k) for k in ("dist_km", "log dist_km", "same_nta")]

def scores(T, N, blocks=4):
    """validation scores for training sites T (cross fitted over time) and sites N"""
    q = np.full(len(F["s"]), np.nan), np.full(len(F["s"]), np.nan)
    for j, pair in enumerate((False, True)):
        for b in np.array_split(T, blocks): r = rows(b); q[j][r] = noise_fit(np.setdiff1d(T, b), pair).predict(seen(r, pair))
        r = rows(N); q[j][r] = noise_fit(T, pair).predict(seen(r, pair))
    return {"sale": q[0], "pair": q[1]}
def _cfg(j): k, name = j; T, N, q = W["RV"][k]; return k, name, N, value_(N, q, train(T, q, CFGS[name]))[:, 0]
def simple(n): c = CFGS[n]; return (len(c["val"]), c["val"] == ("pair",), c["adj"] != "fund", -c["l2"], -c["area"])

def version(Q0, i, start, cut, first_val):
    day, known = F0["day"], F0["known"]; s0 = D(start, 1, 1); Q = Q0
    if start > 2010: Q = [{**q, "c": q["c"][m], "X": q["X"][m], "y": q["y"][m]} for q in Q0 for m in [A["day"][q["c"]] >= s0]]
    TR = S2.trend_table([q["t"] for q in Q]); FX = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); y = np.array([q["a"] for q in Q]); h = np.full(len(A["y"]), np.nan); edges = [D(v, 1, 1) for v in range(start + 1, 2021) if D(v, 1, 1) < cut] + [cut, END]
    def fund(lo, hi): t = (day >= s0) & (known < lo - LEAD); return lo, hi, t.sum(), (LEARN["CatBoost"]().fit(FX[t], y[t]).predict(FX[(day >= lo) & (day < hi)]) if t.sum() >= 100 else None)
    for lo, hi, n, p in Parallel(4, prefer="threads")(delayed(fund)(a, b) for a, b in zip(edges, edges[1:])):
        if p is not None: h[i[(day >= lo) & (day < hi)]] = p
    F.clear(); F.update(F0); F.update(h=h); F.update(flat(Q, i, h)); ok = np.isfinite(h[i]) & (F["n"] >= 4); per = [(a, b) for a, b in zip(edges, edges[1:]) if a >= D(first_val, 1, 1) and b <= cut]
    ids = [(np.nonzero(ok & (known < a - LEAD) & (day >= s0))[0], np.nonzero(ok & (day >= a) & (day < b))[0]) for a, b in per]; ids = [x for x in ids if len(x[0]) >= 150 and len(x[1])]; first_val = 2000 + int(min(day[x[1]].min() for x in ids) / 365.25); final = np.nonzero(ok & (known < cut - LEAD) & (day >= s0))[0], np.nonzero((F["n"] >= 4) & (day >= cut))[0]
    out = Parallel(4, prefer="threads")(delayed(scores)(T, N) for T, N in ids + [final]); W["RV"] = {k: (*a, q) for k, (a, q) in enumerate(zip(ids, out))}; R = {n: np.full(len(day), np.nan) for n in CFGS}
    with mp.get_context("fork").Pool(13) as p:
        for k, n, N, e in p.imap_unordered(_cfg, [(k, n) for k in W["RV"] for n in CFGS]): R[n][N] = e
    m = {n: mae(e) for n, e in R.items()}; lock = min((n for n in m if m[n] <= min(m.values()) * 1.005), key=lambda n: (simple(n), m[n])); T, N = final; q = out[-1]; M = train(T, q, CFGS[lock]); e = np.full(len(day), np.nan); V = value_(N, q, M); e[N] = V[:, 0]
    # the same design with no notion of closeness anywhere in weights or validation
    keep = F["X"]; F["X"] = keep.copy(); F["X"][:, NEAR] = 0; q2 = scores(T, N); M2 = train(T, q2, CFGS[lock]); far = np.full(len(day), np.nan); far[N] = value_(N, q2, M2)[:, 0]; F["X"] = keep
    print(f"\nFROM {start}: fundamentals learn from {((day >= s0) & (known < cut - LEAD)).sum()} sales, the other parts from {len(T)}, design chosen on {sum(len(b) for _, b in ids)} sales from {first_val} on: {lock} ({g_(R[lock]):.1f}% {m[lock]:.4f} there)\n   share of the fundamentals gap adjusted {np.round(M['adj'][:, 0] / M['ds'][0], 2)}, average comp distance {V[:, 3].mean():.2f} km", flush=True); return e, far

def simple_rules(Q, i, t):
    """5 random nearby comps (50 draws) and the 8 closest, both from the usual pool"""
    rng = np.random.default_rng(0); r, c = np.full((len(Q), 50), np.nan), np.full(len(Q), np.nan)
    for a in np.nonzero(t)[0]:
        q = Q[a]; y = q["y"][pool(q, 3., 2)]; m = pool(q, 5., REC_YEARS[F0["ar"][a]])
        if len(y) >= 4: r[a] = [rng.choice(y, min(5, len(y)), replace=False).mean() - q["a"] for _ in range(50)]
        if m.any(): c[a] = q["y"][m][np.argsort(q["X"][m][:, 0])[:8]].mean() - q["a"]
    return r, c

def edge(name, r, c, e, far, m):
    """shares of the edge. In order: closest first, the model adds the rest. Fair split (Shapley): averages that with the model going first without closeness"""
    a, b, d, f = (np.abs(x[m]) for x in (r, c, e, far)); a = a.mean(1); ok = np.isfinite(a + b + d + f); a, b, d, f = a[ok], b[ok], d[ok], f[ok]; ix = np.random.default_rng(1).integers(0, len(a), (4000, len(a))); A_, B_, D_, F_ = (x[ix].mean(1) for x in (a, b, d, f)); tot = A_ - D_; s1 = (B_ - D_) / tot; s2 = ((B_ - D_) + (A_ - F_)) / 2 / tot; q = lambda x: "{:.0%} to {:.0%}".format(*np.quantile(x, [.025, .975])); T = a.mean() - d.mean()
    print(f"  {name:34s} n {len(a)}: random {np.mean([g_(r[m][ok][:, j]) for j in range(50)]):.1f}% {a.mean():.4f} | 8 closest {g_(c[m][ok]):.1f}% {b.mean():.4f} | model without closeness {g_(far[m][ok]):.1f}% {f.mean():.4f} | full model {g_(e[m][ok]):.1f}% {d.mean():.4f}\n      closest {(a.mean()-b.mean())/T:.0%}, model on top {(b.mean()-d.mean())/T:.0%} (95% {q(s1)}, chance above half {np.mean(s1 > .5):.0%}, p model beats closest {wilcoxon(b - d).pvalue:.1g}) | fair split: model {((b.mean()-d.mean())+(a.mean()-f.mean()))/2/T:.0%} (95% {q(s2)}, above half {np.mean(s2 > .5):.0%})")

def main():
    global F0
    Q, i, day, known, ar = sites(2010); F0 = dict(day=day, known=known, ar=ar, i=i); E = K.CACHE / "err"; inst, live = np.load(E / "chain_err.npy"), np.load(E / "live_err.npy")
    for title, cut in (("MAIN SPLIT March 1, 2020", D(2020, 3, 1)), ("SENSITIVITY June 15, 2019", D(2019, 6, 15))):
        print(f"\n===== {title}: {(day < cut).sum()} before, {(day >= cut).sum()} after ({(day < cut).mean():.0%} / {(day >= cut).mean():.0%})"); t = day >= cut; r, c = simple_rules(Q, i, t); V = {s: version(Q, i, s, cut, f) for s, f in ((2010, 2014), (2016, 2018))}; a, b = V[2010][0], V[2016][0]
        P = [("all after the split", t)] + [(AREAS[k], t & (ar == k)) for k in range(3)] + [("before rate hikes (to Mar 2022)", t & (day < D(2022, 3, 16))), ("after rate hikes", day >= D(2022, 3, 16)), ("2021 to 2024", day >= CUT)]
        print("\ntypical miss, mean log error      from 2010            from 2016            p       installed (yearly)   p vs 2010   8 closest")
        for n, m in P:
            w = lambda x, z: (lambda d: wilcoxon(d[np.isfinite(d) & (np.abs(d) > 1e-12)]).pvalue)(np.abs(x[m]) - np.abs(z[m])); print(f"  {n:32s} {g_(a[m]):.1f}% {mae(a[m]):.4f}   {g_(b[m]):.1f}% {mae(b[m]):.4f}   {w(a, b):.3f}   {g_(inst[m]):.1f}% {mae(inst[m]):.4f}   {w(inst, a):.3f}   {g_(c[m]):.1f}% {mae(c[m]):.4f}   lean {100*np.expm1(np.nanmedian(a[m])):+.0f}% {100*np.expm1(np.nanmedian(b[m])):+.0f}%")
        print("\nWHERE THE EDGE COMES FROM"); edge("from 2010", r, c, *V[2010], t); edge("from 2016", r, c, *V[2016], t)
        for s in V: edge(f"from {s}, 2021 to 2024 only", r, c, *V[s], day >= CUT)
        np.savez(E / f"split_{cut}.npz", r=r, c=c, **{f"e{s}": v[0] for s, v in V.items()}, **{f"f{s}": v[1] for s, v in V.items()})
if __name__ == "__main__": main()
