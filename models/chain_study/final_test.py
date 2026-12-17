"""The agreed version (2026-12-16): the installed model with equal weights on the picked sales and one set of settings for the whole city. Everything else is kept.
Every layer is taken out of THIS version, one at a time, and everything after it retrained. Locked test, 2016 to 2024. p: paired Wilcoxon, then Holm over the 6 layer tests.
Also: the price step 1 would give by itself, and one big model that does steps 2 to 5 in one go. Saves .cache/err/final_test.json"""
import json
from layers import *
NEW = {**L, "area": np.inf}; G = {}
JOBS = {"agreed version": dict(cfg=NEW, equal=True), "locked model": dict(cfg=L), "equal weights only": dict(cfg=L, equal=True), "one city only": dict(cfg=NEW),
        "without short copy": dict(cfg=NEW, equal=True, c="long"), "without long copy": dict(cfg=NEW, equal=True, c="short"), "without evidence": dict(cfg={**NEW, "val": ()}, equal=True), "without adjustment": dict(cfg=NEW, equal=True, noadj=True),
        "without similarity": dict(cfg={**NEW}, equal=True, flatX=True), "without fundamentals": dict(cfg=NEW, equal=True, c="blind"),
        "fixed share 50%": dict(cfg=NEW, equal=True, sh=.5), "fixed share 60%": dict(cfg=NEW, equal=True, sh=.6), "evidence from the sale alone": dict(cfg={**NEW, "val": ("sale",)}, equal=True)}
def job(n):
    j = JOBS[n]; C = {"long": G["C"][1:], "short": G["C"][:1], "blind": G["B"]}.get(j.get("c"), G["C"])
    if j.get("noadj"): C = [(w, R, {**f, "D": np.zeros_like(f["D"])}, VQ, M) for w, R, f, VQ, M in C]
    sh = j.get("sh"); return n, run(C, G["ys"], j["cfg"], change=(lambda M: {**M, "adj": np.full_like(M["adj"], sh) * M["ds"]}) if sh else None, flatX=j.get("flatX", False), equal=j.get("equal", False))
def blind_copies(C, ys):
    out = []
    for w, R, f, VQ, Ms in C:
        F.clear(); F.update({**f, "X": f["X"].copy(), "V": f["V"].copy(), "D": f["D"].copy()}); F["X"][:, [SIM.index(k) for k in SIM if "fundamentals" in k]] = 0; F["V"][:, 0] = np.nan; F["D"][:, 0] = 0; CH.WINDOW = w; out.append((w, R, dict(F), build(ys), None))
    return out
def big(C, ys):
    """one model instead of steps 2 to 5: learns straight from pairs of sites how far the site's price lands from the sale's, then averages what the 8 closest sales say. Same windows, two copies"""
    from catboost import CatBoostRegressor
    P = []
    for _, _, f, VQ, _ in C:
        F.clear(); F.update(f); Z = np.hstack([F["V"], F["X"], F["D"]]); n = len(F["n"]); p = np.full(n, np.nan)
        def one(v):
            T, N, _, _ = VQ[v]; r = rows(T); o = np.lexsort((F["X"][r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; r = r[np.arange(len(r)) - np.searchsorted(b, b) < 30]
            m = CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=0, verbose=0, thread_count=3).fit(Z[r], F["a"][F["s"][r]] - F["y"][r], sample_weight=1 / np.minimum(F["n"][F["s"][r]], 30)); out = {}
            for a in N: k = near(a); out[a] = float((F["y"][k] + m.predict(Z[k])).mean())
            return out
        for out in Parallel(5, prefer="threads")(delayed(one)(v) for v in ys):
            for a, x in out.items(): p[a] = x
        P.append(p)
    return np.mean(P, 0) - C[0][2]["a"]
def main():
    ys = list(range(2016, 2025)); G["ys"] = ys; G["C"] = C = copies(ys); G["B"] = blind_copies(C, ys); E = {}
    E["step 1 alone"] = np.mean([f["h"][f["i"]] for _, _, f, _, _ in C], 0) - C[0][2]["a"]; E["one big model"] = big(C, ys); print("trees done", flush=True)
    with mp.get_context("fork").Pool(7) as p:
        for n, e in p.imap_unordered(job, list(JOBS), chunksize=1): E[n] = e; print("  done", n, flush=True)
    d = C[0][2]["day"]; t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)) & np.all([np.isfinite(e) for e in E.values()], 0); ix = np.random.default_rng(0).integers(0, t.sum(), (4000, t.sum())); ape = lambda e: 100 * float(np.median(np.abs(np.expm1(e[t])))); R = {"sales": int(t.sum())}; print(t.sum(), "sales")
    def cmp(e, b): x = np.abs(e[t]) - np.abs(b[t]); z = x[np.abs(x) > 1e-12]; return [ape(e), 100 * float(np.abs(e[t]).mean()), 100 * float(x.mean()), *map(float, 100 * np.quantile(x[ix].mean(1), [.025, .975])), float(wilcoxon(z).pvalue) if len(z) else 1.]
    B = E["agreed version"]; lay = [n for n in JOBS if n.startswith("without")]; R["against agreed"] = {n: cmp(e, B) for n, e in E.items()}; R["agreed against locked"] = cmp(B, E["locked model"])
    o = sorted(lay, key=lambda n: R["against agreed"][n][5]); mx = 0; R["holm"] = {}
    for q, n in enumerate(o): mx = max(mx, min(1, R["against agreed"][n][5] * (len(o) - q))); R["holm"][n] = mx
    for n, r in R["against agreed"].items(): print(f"  {n:30s} {r[0]:.1f}%  log {r[1]:.2f}  {r[2]:+.2f} [{r[3]:+.2f}, {r[4]:+.2f}]  p {r[5]:.2e}" + (f"  corrected {R['holm'][n]:.2e}" if n in R["holm"] else ""))
    print("agreed against locked", np.round(R["agreed against locked"], 3)); R["shares"] = {}
    for c in C:
        F.clear(); F.update(c[2]); R["shares"][str(c[0])] = {v: float((lambda M: M["adj"][0, 0] / M["ds"][0])(train(c[3][v][0], c[3][v][2], NEW))) for v in ys}
    print("learned share, one city:", {k: {v: round(x, 2) for v, x in s.items()} for k, s in R["shares"].items()}); json.dump(R, open(K.CACHE / "err" / "final_test.json", "w"), indent=1); np.savez(K.CACHE / "err" / "final_test.npz", t=t, **E)
if __name__ == "__main__": main()
