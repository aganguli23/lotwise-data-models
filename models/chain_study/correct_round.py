"""Step 3 with a trained correction for every pair instead of one share of the fundamentals gap for all (the user's question, 2026-12-16). 2003 to 2015 sales, judged on 2008 to 2015, agreed version, without value as a
building, 3 random seeds. Written before any result was seen. Steps 1, 2 and 4 stay, and steps 3 and 4 are still trained together: the model says how far to move each sale, the chain learns how far to trust it.
  today         one learned share of the gap
  flexible      still the gap, but the share may depend on how big the gap is and on how good the evidence is (3 numbers instead of 1)
  lot model     CatBoost learns the price difference between two lots from how the lots differ, signed: 13 differences, 27 gaps and both fundamentals scores. It never sees the sale's price
  full model    the same, and it also sees everything step 2 sees about the sale, its price included. Close to a direct price model in disguise, so for reference: the user's rule is no direct price model
RULE          more complex, so it has to win: it replaces the single share only when the final miss is lower with p under 0.05, corrected for the 2 versions that could be used (flexible, lot model)
Training sites are scored by models that did not see them (4 time blocks), as in step 2. Saves err/factors/correct.json"""
from evidence_round import *
from catboost import CatBoostRegressor
KIND = ("today", "flexible", "lot model", "full model"); AS4 = T4["asis_gap"]
def near30(ids):
    r = rows(ids); o = np.lexsort((F["X"][r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; return r[np.arange(len(r)) - np.searchsorted(b, b) < 30]
def job(j):
    kind, seed = j; CH.SEED = seed; H = step1(BASE1 - {9}); P_, n, sh = {}, len(G["Q"]), []
    for c, w in enumerate(WINDOWS):
        F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); CH.WINDOW = w; seen_ = [k for k in range(45) if k not in (3, 18 + AS4[0])]; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r]])[:, seen_]; X0, D0_ = F["X"], F["D"]; use = np.isin(np.arange(NG), [k for k in range(NG) if k not in AS4])
        signed = [k for k, d in enumerate(DIFF) if d != "asis"]; Z = np.column_stack([D0_[:, signed], X0[:, use], H[c][G["i"][F["s"]]], H[c][F["c"]]])
        if kind == "full model": Z = np.hstack([Z, F["V"][:, [k for k in range(18) if k != 3]]])
        for v in range(2008, 2016):
            f = OUT_ / f"cr_{w}_{v}_{seed}.pkl"
            if f.exists(): T, N, q = pickle.load(open(f, "rb"))
            else: _, T, N, q, _ = CH.validation(v, True); pickle.dump((T, N, q), open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f)
            cfg = {**NEW_, "val": ("pair",)}
            if "model" in kind:
                def fit(ids): r = near30(ids); s = F["s"][r]; return CatBoostRegressor(iterations=400, depth=5, learning_rate=.05, l2_leaf_reg=10, loss_function="MAE", random_seed=seed, verbose=0, thread_count=3, allow_writing_files=False).fit(Z[r], F["a"][s] - F["y"][r], sample_weight=1 / np.minimum(F["n"][s], 30))
                g = np.zeros(len(F["s"]))
                for b in np.array_split(T, 4): r = rows(b); g[r] = fit(np.setdiff1d(T, b)).predict(Z[r])
                r = rows(N); g[r] = fit(T).predict(Z[r]); F["D"] = D0_.copy(); F["D"][:, 0] = g
            if kind == "flexible": r = rows(np.r_[T, N]); g = D0_[:, 0]; z = np.zeros(len(g)); z[r] = (q[r] - q[rows(T)].mean()) / q[rows(T)].std(); F["D"] = np.column_stack([g, g * np.abs(g), g * z, D0_[:, 3:]]); cfg["adj"] = "flex"
            F["X"] = X0 * use; M = train(T, {"pair": q}, cfg); sh.append((M["adj"][0] / M["ds"]).tolist())
            for a in N: P_.setdefault(a, []).append(scores_cfg(a, {"pair": q}, M))
            F["X"], F["D"] = X0, D0_
    e = np.full(n, np.nan)
    for a, p in P_.items(): e[a] = price(a, p, True) - F["a"][a]
    return kind, seed, np.abs(e), np.mean(sh, 0).tolist()
def main():
    setup(2008, D(2016, 1, 1)); R = {}; E = {}
    for ks in (KIND[:1], KIND[1:]):
        with mp.get_context("fork").Pool(5, maxtasksperchild=1) as p:
            for k, s, e, sh in p.imap_unordered(job, [(k, s) for s in (1, 2, 3) for k in ks], chunksize=1): E[k, s] = (e, sh); print("done", k, s, "trust in the correction", np.round(sh, 2).tolist(), flush=True)
    m = {k: np.mean([E[k, s][0] for s in (1, 2, 3)], 0) for k in KIND}
    for k in KIND: x = m[k] - m["today"]; x = x[np.isfinite(x)]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; R[k] = dict(log=100 * float(np.nanmean(m[k])), typical=100 * float(np.nanmedian(np.expm1(m[k]))), change=100 * float(x.mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), p=float(wilcoxon(z).pvalue) if len(z) else 1.)
    a, b = sorted(("flexible", "lot model"), key=lambda k: R[k]["p"]); R[a]["holm"] = min(1, 2 * R[a]["p"]); R[b]["holm"] = max(R[a]["holm"], R[b]["p"])
    for k, r in R.items(): print(f"{k:12s}", {a: round(b, 4) for a, b in r.items()}, flush=True)
    json.dump(R, open(OUT_ / "correct.json", "w"), indent=1)
if __name__ == "__main__": main()
