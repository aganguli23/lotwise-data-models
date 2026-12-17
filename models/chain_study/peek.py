"""One early look at a likely version on 2016 to 2024, at the user's request (2026-12-16 07:40). Nothing is chosen from it."""
import time; t0 = time.time()
from combo import *
from catboost import CatBoostRegressor
PR = json.load(open(OUT_ / "proven.json"))["columns"]["proven only"]
def fit1(j):
    cols, w, v = j; CH.WINDOW = w; t = CH.learn(v, G["day"], G["known"]); b = (G["day"] >= D(v, 1, 1)) & (G["day"] < D(v + 1, 1, 1)); Z = G["X"][:, cols]
    return w, v, np.mean([CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=1, allow_writing_files=False).fit(Z[t], G["y"][t]).predict(Z[b]) for k in range(3)], 0)
def fast1(s1):
    """step1() with the years side by side, kept in the same file"""
    cols = sorted(s1); f = FA.OUT_ / f"s1_{G['last']}_{hashlib.md5(str(cols).encode()).hexdigest()[:12]}.pkl"
    if f.exists(): return
    H = {w: np.full(len(A["y"]), np.nan) for w in WINDOWS}
    with mp.get_context("fork").Pool(14) as p:
        for w, v, x in p.imap_unordered(fit1, [(cols, w, v) for w in (10.5, 3.5) for v in range(G["last"], K.FROM + 1, -1)], chunksize=1): H[w][G["i"][(G["day"] >= D(v, 1, 1)) & (G["day"] < D(v + 1, 1, 1))]] = x
    pickle.dump([H[w] for w in WINDOWS], open(f, "wb"))
def ev1(j):
    V, seed, c, v = j; H = step1(V["s1"]); s1, s2 = V["s1"], V["s2"]; f = CD / f"e_{h_(V['tag'], sorted(s1), sorted(s2), seed, WINDOWS[c], v, G['last'])}.pkl"
    if f.exists(): return
    frames(H, c); VX = G["VX"][F["c"]]; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r], VX[r]])[:, sorted(s2)]; CH.SEED = seed; _, T, N_, q, _ = CH.validation(v, True); pickle.dump((T, N_, q.astype(np.float32)), open(f, "wb"))
def main():
    prep("_03", 2016, D(2025, 1, 1)); nr = len(G["names"]); s1 = (BASE1 - {9, 14} - set(range(35, 63))) | {64, 68, 69, 70} | set(range(RAW1, RAW1 + nr)); V = dict(tag="_03", s1=s1, s2=set(PR), k=1, topics=TOP, log=True); fast1(s1); print("step 1 done", round(time.time() - t0), "s", flush=True); ys = range(2016, 2025)
    with mp.get_context("fork").Pool(6, maxtasksperchild=4) as p: p.map(ev1, [(V, 1, c, v) for v in ys for c in (1, 0)], chunksize=1)
    e, info = value(V, ys); new = np.full(len(G["Q"]), np.nan); at = {str(A["id"][i]): k for k, i in enumerate(G["i"])}; [new.__setitem__(at[s], x[0]) for s, x in e.items()]
    z = np.load(K.CACHE / "err" / "final_test.npz"); d = G["day"]
    for n in ("agreed version", "locked model"):
        b = z[n][:len(new)]; t = (d >= D(2016, 1, 1)) & np.isfinite(new) & np.isfinite(b); x = np.abs(new[t]) - np.abs(b[t]); ape = lambda q: 100 * np.median(np.abs(np.expm1(q))); bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); print(f"{n}: n {t.sum()} typical new {ape(new[t]):.1f}% old {ape(b[t]):.1f}% | average error new {100*np.abs(new[t]).mean():.2f} old {100*np.abs(b[t]).mean():.2f} change {100*x.mean():+.2f} [{np.quantile(bt,.025):+.2f}, {np.quantile(bt,.975):+.2f}] p {wilcoxon(x).pvalue:.4f}")
    h = np.mean([q[G["i"]] for q in step1(s1)], 0) - G["y"]; o = z["step 1 alone"][:len(h)]; t = (d >= D(2016, 1, 1)) & np.isfinite(o); print(f"step 1 alone: new {100*np.median(np.abs(np.expm1(h[t]))):.1f}% {100*np.abs(h[t]).mean():.2f} | old {100*np.median(np.abs(np.expm1(o[t]))):.1f}% {100*np.abs(o[t]).mean():.2f}"); print(round(time.time() - t0), "s")
if __name__ == "__main__": main()
