"""Why the chain looks the way it does (2026-12-16). Every choice is swapped for its alternative, retrained, and valued on the same full rolling test as the installed model (2016 to 2024,
each year by models that only knew earlier sales, two copies averaged before picking). Run after the fact to explain the design: nothing is chosen here.
Also: how much one random seed moves the final price in step 2. Saves .cache/err/design.json"""
import json
import test as CT
from blend import *
L = CT.LOCK

def run(C, ys, cfg=L, change=None, flatX=False, equal=False):
    """errors of the blended copies with another recipe. change(M): edit a trained recipe. flatX: similarity sees nothing but the evidence score"""
    n = len(C[0][2]["n"]); e = np.full(n, np.nan); parts = {v: [] for v in ys}; Ms = []
    for _, _, f, VQ, M0 in C:
        F.clear(); F.update(f)
        if flatX: F["X"] = np.zeros_like(f["X"])
        for v in ys:
            T, N, q, _ = VQ[v]; M = M0[v] if cfg is L and not flatX else train(T, q, cfg); M = change(M) if change else M; Ms.append(M); parts[v].append({a: scores_cfg(a, q, M) for a in N})
    for v in ys:
        for a in C[0][3][v][1]: e[a] = price(a, [p[a] for p in parts[v]], equal) - F["a"][a]
    return e
def scores_cfg(a, q, M):
    r = np.arange(F["st"][a], F["st"][a] + F["n"][a]); X, Dd = design(r, q, M["cfg"]); k = F["ar"][a]; return -((X - M["mu"]) / M["sd"]) @ M["w"][k], (np.clip(Dd, M["lo"], M["hi"]) / M["ds"]) @ M["adj"][k]
def price(a, parts, equal=False):
    s, ad = (np.mean([p[j] for p in parts], 0) for j in range(2)); o, w = weigh(s, None); y = F["y"][F["st"][a]:F["st"][a] + F["n"][a]]; return float((np.full(len(o), 1 / len(o)) if equal else w) @ (y[o] + ad[o]))

def main():
    ys = range(2016, 2025); C = copies(ys); d = C[0][2]["day"]; t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)); base = run(C, ys); t &= np.isfinite(base); ape = lambda e: 100 * float(np.median(np.abs(np.expm1(e[t])))); R = {}
    def say(name, e):
        x = np.abs(e[t]) - np.abs(base[t]); x = x[np.isfinite(x) & (np.abs(x) > 1e-12)]; R[name] = [round(ape(e), 2), round(mae(e[t]), 4), float(wilcoxon(x).pvalue) if len(x) else 1.]; print(f"  {name:58s} typical miss {ape(e):.1f}%  mean log error {mae(e[t]):.4f}  p {R[name][2]:.4f}", flush=True)
    print(int(t.sum()), "sales"); say("installed", base)
    print("step 2, evidence"); say("no evidence step", run(C, ys, {**L, "val": ()})); say("evidence from the sale's own 18 facts only", run(C, ys, {**L, "val": ("sale",)})); say("both kinds of evidence", run(C, ys, {**L, "val": ("sale", "pair")}))
    print("step 3, adjustment: what it is based on"); say("10 itemized adjustments", run(C, ys, {**L, "adj": "facts"})); say("itemized plus neighborhood, vacancy and time", run(C, ys, {**L, "adj": "all"}))
    print("step 3, adjustment: a fixed share for everyone instead of the learned one")
    for sh in (0, .25, .5, .6, .75, 1.): say(f"move {sh:.0%} of the way", run(C, ys, change=lambda M, sh=sh: {**M, "adj": np.full_like(M["adj"], sh) * M["ds"]}))
    print("steps 4 and 5, similarity and average"); say("CatBoost evidence alone sets the weights", run(C, ys, {**L}, flatX=True)); say("same sales, equal weights", run(C, ys, equal=True)); say("one city model, no area differences", run(C, ys, {**L, "area": np.inf}))
    R["shares"] = {str(c[0]): {v: np.round(c[4][v]["adj"][:, 0] / c[4][v]["ds"][0], 3).tolist() for v in ys} for c in C}; print("learned shares, Manhattan, Brooklyn, other:", R["shares"])
    print("random seeds of step 2 (10), everything else the same"); S = []
    for k in range(10):
        e = np.full(len(d), np.nan); parts = {}
        for _, _, f, VQ, M0 in C:
            F.clear(); F.update(f)
            def one_(v):
                from catboost import CatBoostRegressor
                T, N, q, m = VQ[v]; p = m["pair"].get_all_params(); r = rows(T); o = np.lexsort((F["X"][r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; pos = np.arange(len(r)) - np.searchsorted(b, b); r = r[pos < 30]; u = F["a"][F["s"][r]] - F["y"][r] - F["D"][r, 0]
                g = CatBoostRegressor(iterations=250, depth=4, learning_rate=.05, l2_leaf_reg=30, loss_function="RMSE", random_seed=k, verbose=0, thread_count=3).fit(seen(r, True), np.log(np.abs(u) + .05), sample_weight=1 / np.minimum(F["n"][F["s"][r]], 30)); z = np.full(len(F["s"]), np.nan); rn = rows(N); z[rn] = g.predict(seen(rn, True)); return v, z
            for v, z in Parallel(4, prefer="threads")(delayed(one_)(v) for v in ys): parts.setdefault(v, []).append({a: scores_cfg(a, {"pair": z}, M0[v]) for a in VQ[v][1]})
        for v in ys:
            for a in C[0][3][v][1]: e[a] = price(a, [p[a] for p in parts[v]]) - F["a"][a]
        S.append(e[t])
    S = np.array(S); R["step2_seed_noise_pct"] = round(100 * float(np.median(S.std(0, ddof=1))), 2); m1 = np.mean([100 * np.median(np.abs(np.expm1(x))) for x in S]); print(f"  one seed moves the final price by {R['step2_seed_noise_pct']}% (typical), miss with one seed {m1:.2f}%, averaging the 10 prices {100*np.median(np.abs(np.expm1(S.mean(0)))):.2f}%, mean log error {mae(S):.4f} and {mae(S.mean(0)):.4f}")
    json.dump(R, open(K.CACHE / "err" / "design.json", "w"), indent=1)
if __name__ == "__main__": main()
