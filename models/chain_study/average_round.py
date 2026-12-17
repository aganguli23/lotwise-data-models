"""Step 2 as the average of 5 models with different random seeds instead of one (the user's choice, 2026-12-16). 2003 to 2015 sales, judged on 2008 to 2015, agreed version, without value as a building.
Five averages (25 models) against the same 25 models one at a time. Written before any result was seen: averaging is used unless the final miss is significantly worse. Saves err/factors/average.json"""
from factors import *
def ev(s):
    """step 2's predictions with one random seed, for both copies and every year"""
    CH.SEED = s; H = step1(BASE1 - {9}); out = {}
    for c, w in enumerate(WINDOWS):
        F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); CH.WINDOW = w; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r]])[:, [k for k in range(45) if k not in (3, 18 + T4["asis_gap"][0])]]
        for v in range(2008, 2016): _, T, N, q, _ = CH.validation(v, True); out[c, v] = (T, N, q.astype(np.float32))
    return s, out
def job(qs):
    """the final values when step 2 is the average of these seeds"""
    H = step1(BASE1 - {9}); P_, n = {}, len(G["Q"]); noise = np.full((2, n), np.nan)
    for c, w in enumerate(WINDOWS):
        F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); X0 = F["X"]; X4 = X0 * np.isin(np.arange(NG), [k for k in range(NG) if k not in T4["asis_gap"]])
        for v in range(2008, 2016):
            T, N, _ = W["ev"][qs[0]][c, v]; q = np.mean([W["ev"][s][c, v][2].astype(float) for s in qs], 0); r = rows(N); o = np.lexsort((X0[r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; r = r[np.arange(len(r)) - np.searchsorted(b, b) < 30]; e = np.log(np.abs(F["a"][F["s"][r]] - F["y"][r] - F["D"][r, 0]) + .05); s = F["s"][r]; noise[c, N] = (np.bincount(s, (e - q[r]) ** 2, n) / np.maximum(np.bincount(s, minlength=n), 1))[N]
            F["X"] = X4; M = train(T, {"pair": q}, {**NEW_, "val": ("pair",)}); [P_.setdefault(a, []).append(scores_cfg(a, {"pair": q}, M)) for a in N]; F["X"] = X0
    e = np.full(n, np.nan)
    for a, p in P_.items(): e[a] = price(a, p, True) - F["a"][a]
    return qs, np.abs(e), noise.mean(0)
def main():
    setup(2008, D(2016, 1, 1)); one_ = [(s,) for s in range(1, 26)]; five = [tuple(range(5 * k + 1, 5 * k + 6)) for k in range(5)]
    with mp.get_context("fork").Pool(5, maxtasksperchild=2) as p: W["ev"] = dict(p.imap_unordered(ev, range(1, 26), chunksize=1))
    with mp.get_context("fork").Pool(12) as p: R = {q: (e, z) for q, e, z in p.imap_unordered(job, five + one_, chunksize=1)}
    m = lambda qs, j: np.mean([R[q][j] for q in qs], 0); O = {}
    for j, t in ((1, "step 2 error"), (0, "final miss")):
        a, b = m(five, j), m(one_, j); x = a - b; x = x[np.isfinite(x)]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); sp = lambda qs: [100 * float(np.nanmean(R[q][j])) for q in qs]; O[t] = dict(five=float(np.mean(sp(five))), one=float(np.mean(sp(one_))), change=100 * float(x.mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), p=float(wilcoxon(x).pvalue), sd_five=float(np.std(sp(five), ddof=1)), sd_one=float(np.std(sp(one_), ddof=1)), worst_five=max(sp(five)), worst_one=max(sp(one_))); print(t, {k: round(v, 4) for k, v in O[t].items()}, flush=True)
    json.dump(O, open(OUT_ / "average.json", "w"), indent=1)
if __name__ == "__main__": main()
