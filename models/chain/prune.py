"""Simplify the land value model (2026-12-16): take out every layer and input that barely matters. Judged on the full rolling test, 2016 to 2024: every year is valued by models that learned only from the years before it. It stops at
2024 because a sale is only known to be a site once a permit follows within 2 years: for later sales we see the fast filers only.
Rule: a piece goes when leaving it out (and retraining everything after it) leaves the average log error within 0.05 points in 100 of where it started, counted over everything removed so far. The least useful go first, in small groups that
are checked together. The user's rules stay: 4 to 8 adjusted sales, 5 km, weights learned from data. Saves .cache/err/prune.json"""
import json
from design import *
import chain as CH
TOL = .05; R = {}
X1 = {"lot profile (28 components)": range(35, 63), "building class (9)": range(22, 31), "borough (4)": range(31, 35), "own last sale (2)": (19, 20), "neighborhood price level": (18,), "price trend": (21,), "overlay and special district": (14, 15), "subway distance": (12,), "foot traffic": (13,),
      "homes on the lot": (16,), "year built": (17,), "lots in sale": (11,), "city valuation": (10,), "value as a building": (9,), "built ratio": (8,), "bonus density": (7,), "density": (6,), "frontage": (5,), "land size": (4,), "buildable size": (3,)}
def mean_err(e, m): return 100 * float(np.nanmean(np.abs(e[m])))
def _tr(j):
    c, v, dropX = j; w, R_, f, VQ, _ = W["C"][c]; F.clear(); F.update(f)
    if dropX: F["X"] = f["X"].copy(); F["X"][:, list(dropX)] = 0
    T, N, q, _ = VQ[v]; M = train(T, q, W["cfg"]); return c, v, {a: scores_cfg(a, q, M) for a in N}
def run2(C, ys, cfg, dropX=(), pool=None, equal=False):
    n = len(C[0][2]["n"]); e = np.full(n, np.nan); P = {}
    for c, v, s in map(_tr, [(c, v, dropX) for c in range(len(C)) for v in ys]):
        for a, x in s.items(): P.setdefault(a, []).append(x)
    F.clear(); F.update(C[0][2])
    for a, p in P.items(): e[a] = price(a, p, equal) - F["a"][a]
    return e
def _var(dx): return run2(W["C"], W["ys"], W["cfg"], dx)
def build_sale(ys, w, cut=()):
    """evidence from the sale's own facts only, without the facts in cut"""
    CH.WINDOW = w
    if len(cut): F["V"] = F["V"].copy(); F["V"][:, list(cut)] = 0
    res = Parallel(1)(delayed(CH.validation)(v, False) for v in ys); return {v: (T, N, {"sale": q}, {"sale": m}) for v, T, N, q, m in res}
def fits(Q, i, day, known, ar, ys, cut1=(), seeds=3, cut2=()):
    from catboost import CatBoostRegressor
    class One(S2.Trees):
        def fit(s, X, y):
            import hashlib, os
            X = X.copy(); X[:, list(cut1)] = 0; f = K.CACHE / "err" / "site_models" / f"{hashlib.md5(X.tobytes() + y.tobytes()).hexdigest()}_c{seeds}.pkl"
            if f.exists(): s.ms = pickle.load(open(f, "rb")); return s
            s.ms = [CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=3).fit(X, y) for k in range(seeds)]; pickle.dump(s.ms, open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f); return s
        def predict(s, X): X = X.copy(); X[:, list(cut1)] = 0; return np.mean([m.predict(X) for m in s.ms], 0)
    old = LEARN["CatBoost"]; LEARN["CatBoost"] = One; out = []
    for w in WINDOWS:
        CH.WINDOW = w; h, m, X = CH.fundamentals(Q, i, day, known); F.clear(); F.update(day=day, known=known, ar=ar, i=i, h=h); F.update(flat(Q, i, h)); out.append((w, {"i": i, "h": h}, dict(F), build_sale(ys, w, cut2), None))
    LEARN["CatBoost"] = old; return [(w, r, {**f, **({"V": np.where(np.isin(np.arange(f["V"].shape[1]), list(cut2)), 0, f["V"])} if len(cut2) else {})}, q, _) for w, r, f, q, _ in out]
def task(j):
    """one variant from scratch, in its own process: (name, errors of every site)"""
    name, cut1, seeds, cut2, cfg = j; ys = W["ys"]; C = fits(*W["S"], ys, cut1, seeds, cut2); W.update(C=C, cfg=cfg); return name, run2(C, ys, cfg)
def many(jobs):
    with mp.get_context("fork").Pool(5, maxtasksperchild=1) as p: return dict(p.imap_unordered(task, jobs, chunksize=1))
def main():
    ys = list(range(2016, 2025)); W["S"] = S_ = sites(2010, 10 ** 9); W["ys"] = ys; d = S_[2]; t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)); SALE = {**L, "val": ("sale",)}; ONE = {**SALE, "area": np.inf}; cut1, cut2 = [], []
    err = lambda e: mean_err(e, t)
    def save(): json.dump({**R, "cut1": cut1, "cut2": cut2}, open(K.CACHE / "err" / "prune.json", "w"), indent=1, default=float)
    E = many([("installed", [], 3, (), SALE), ("one city", [], 3, (), ONE), ("one model", [], 1, (), ONE)]); R["evidence sale only"], R["one city"], R["step 1, one model"] = (err(E[k]) for k in ("installed", "one city", "one model")); print({k: round(err(v), 2) for k, v in E.items()}, "(installed here = evidence from the sale alone)", flush=True); H = pickle.load(open(K.CACHE / "err" / "handover_03.pkl", "rb")); assert len(H["out"]) == len(d); lock = H["out"][:, 1] - H["out"][:, 0]; cur = err(lock); R["locked"] = cur; print("locked model", round(cur, 2), "| the bar for everything below", flush=True)
    def search(label, left, mk):
        nonlocal cur
        out = []; R[label] = []
        while left:
            E = many([(n, *mk(out + [n])) for n in left]); res = sorted((err(E[n]) - cur, n) for n in left); R[label].append(res); print(label, [(n, round(v, 2)) for v, n in res], flush=True); ok = [n for v, n in res if v < TOL]; go = ok[: max(1, (len(ok) + 1) // 2)] if ok else []
            if not go: break
            tries = many([(m, *mk(out + go[:m])) for m in sorted({len(go), max(1, len(go) // 2), 1})]) if len(go) > 1 else {1: E[go[0]]}
            m = max([m for m, e in tries.items() if err(e) - cur < TOL], default=1); out += go[:m]; left = [n for n in left if n not in out]; print("  out:", go[:m], f"error {err(tries[m]):.2f}, started at {cur:.2f}", flush=True); save()
        return out
    # step 1: the search went on past its best point (39.35 without these 7, then 39.66 without 13), so it stops here. Full search: err/prune_step1.json
    R["step 1"] = json.load(open(K.CACHE / "err" / "prune_step1.json"))["step 1"]; o1 = ["neighborhood price level", "overlay and special district", "frontage", "borough (4)", "foot traffic", "city valuation", "year built"]; cut1 += [c for n in o1 for c in X1[n]]
    cur = err(many([("x", cut1, 3, (), ONE)])["x"]); R["after step 1"] = cur; print("without the 7 step 1 groups", round(cur, 2), "| the new bar", flush=True)
    o2 = search("step 2", list(VN[1:]), lambda o: (cut1, 3, [VN.index(n) for n in o], ONE)); cut2 += [VN.index(n) for n in o2]; save()
    C = fits(*S_, ys, cut1, 3, cut2); W.update(C=C, cfg=ONE); e = run2(C, ys, ONE); base4 = err(e); print("after steps 1 and 2", round(base4, 2), flush=True); cut4, left = [], list(range(len(SIM))); R["step 4"] = []
    while left:
        with mp.get_context("fork").Pool(12) as p: E = p.map(_var, [tuple(cut4 + [k]) for k in left], chunksize=1)
        res = sorted((err(x) - cur, k) for x, k in zip(E, left)); R["step 4"].append([(v, SIM[k]) for v, k in res]); print("step 4, least useful", [(SIM[k], round(v, 2)) for v, k in res[:6]], flush=True)
        if res[0][0] >= TOL: break
        cut4.append(res[0][1]); left.remove(res[0][1])
    R["cut4"] = cut4; R["kept"] = [SIM[k] for k in left]; e = run2(C, ys, ONE, tuple(cut4)); eq = run2(C, ys, ONE, tuple(cut4), equal=True); C0 = copies(ys); e0 = run(C0, ys); ape = lambda z, m: 100 * float(np.median(np.abs(np.expm1(z[m])))); ar = S_[4]
    for n, z in (("SIMPLE", e), ("SIMPLE, equal weights", eq)):
        for k, m in [("all", t)] + [(AREAS[r], t & (ar == r)) for r in range(3)]:
            g = np.abs(z[m]) - np.abs(e0[m]); g = g[np.isfinite(g)]; bt = 100 * g[np.random.default_rng(0).integers(0, len(g), (4000, len(g)))].mean(1); r = R[f"{n}, {k}"] = [ape(z, m), ape(e0, m), 100 * float(g.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(g[np.abs(g) > 1e-12]).pvalue)]; print(f"{n:22s} {k:16s} typical miss {r[0]:.1f}% (installed {r[1]:.1f}%)  change {r[2]:+.2f} [{r[3]:+.2f}, {r[4]:+.2f}]  p {r[5]:.3f}", flush=True)
    print("kept in step 1:", [n for n in X1 if n not in o1], "| step 2:", [VN[k] for k in range(18) if k not in cut2], "| step 4:", R["kept"]); save()
if __name__ == "__main__": main()
