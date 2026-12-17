"""What every step of the final model is worth (2026-12-16), 2016 to 2024: one step taken out, everything after it retrained, three groups of seeds. p: paired Wilcoxon on each sale's miss, Holm over the six layer tests.
Also simple rules for comparison: 5 random and the 8 closest usable sales within the limit, and the city's own valuation. Saves err/factors/layers_final.json"""
import combo_c as CC
from combo2 import *
def val(V, ys, seed, mode):
    capped(V["cap"]); H = step1(V["s1"]); P_ = {}
    if mode == "without fundamentals": H = [np.full_like(h, 0.) for h in H]
    for c in range(2):
        if (mode == "without short copy" and c == 0) or (mode == "without long copy" and c == 1): continue
        frames(H, c); X0, D0_ = F["X"], F["D"]; tp = {k: v for k, v in V["topics"].items() if not (mode == "without fundamentals" and k == "step 1's gap")}; XX = topics(tp, True, 2008)
        if mode == "without similarity": XX = XX * 0
        if mode == "without fundamentals": VX = G["VX"][F["c"]]; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r], VX[r]])[:, sorted(set(V["s2"]) - {0})]; CH.SEED = seed
        for v in ys:
            F["X"] = X0
            if mode == "without fundamentals": _, T, N_, q, _ = CH.validation(v, True)
            else: T, N_, q = pickle.load(open(CD / f"e_{h_(V['tag'], V['cap'], sorted(V['s1']), sorted(V['s2']), seed, WINDOWS[c], v, G['last'])}.pkl", "rb"))
            F["X"] = XX; F["D"] = D0_ * 0 if mode in ("without adjustment", "without fundamentals") else D0_; ev = mode != "without evidence"; cfg = {**NEW_, "val": ("pair",) if ev else ()}; qq = {"pair": q.astype(float)} if ev else {}; M = train(T, qq, cfg)
            for a in N_: P_.setdefault(a, []).append(scores_cfg(a, qq, M))
        F["X"], F["D"] = X0, D0_
    return {str(A["id"][G["i"][a]]): price(a, p, mode != "learned weights") - F["a"][a] for a, p in P_.items()}
def job(j): m, s = j; return m, s, val(W["V"], range(2016, 2025), s, m)
def main():
    prep("_od0~_od2", 2016, D(2025, 1, 1)); V = W["V"] = {**CC.versions("_od0~_od2")["installed"]}; LAY = ["without fundamentals", "without evidence", "without adjustment", "without similarity", "without short copy", "without long copy"]; M_ = ["final", *LAY, "learned weights"]; O = {}
    with mp.get_context("fork").Pool(7, maxtasksperchild=1) as p:
        for m, s, e in p.imap_unordered(job, [(m, s) for s in (1, 2, 3) for m in M_], chunksize=1): O[m, s] = e
    capped(2.414); frames(step1(V["s1"]), 1); ids = sorted(set.intersection(*[set(e) for e in O.values()])); at = {str(A["id"][G["i"][a]]): a for a in range(len(G["Q"]))}; rng = np.random.default_rng(0); clo, rnd, city, s1 = [], [], [], []; H = step1(V["s1"])
    for i in ids:
        a = at[i]; y = F["y"][F["st"][a]:F["st"][a] + F["n"][a]]; d = F["X"][F["st"][a]:F["st"][a] + F["n"][a], 0]; clo.append(y[np.argsort(d, kind="stable")[:8]].mean() - F["a"][a]); rnd.append([y[rng.choice(len(y), min(5, len(y)), replace=False)].mean() - F["a"][a] for _ in range(20)]); city.append(A["lav"][G["i"][a]] - F["a"][a]); s1.append(np.mean([h[G["i"][a]] for h in H]) - F["a"][a])
    ape = lambda e: 100 * np.abs(np.expm1(np.array(e, float))); med = lambda e: float(np.nanmedian(ape(e))); E = {m: np.array([[O[m, s][i] for i in ids] for s in (1, 2, 3)]) for m in M_}; b = np.abs(E["final"]).mean(0); R = {"n": len(ids), "final": float(np.mean([med(x) for x in E["final"]]))}
    for m in M_[1:]: x = np.abs(E[m]).mean(0) - b; z = x[np.abs(x) > 1e-12]; R[m] = [float(np.mean([med(q) for q in E[m]])), 100 * float(x.mean()), float(wilcoxon(z).pvalue)]
    o = sorted(LAY, key=lambda m: R[m][2]); mx = 0
    for k, m in enumerate(o): mx = max(mx, min(1, R[m][2] * (len(o) - k))); R[m].append(mx)
    rr = np.array(rnd); p_ = lambda e: float(wilcoxon(np.abs(np.array(e, float)) - b).pvalue); R["8 closest"], R["5 random"], R["step 1 alone"] = [med(clo), p_(clo)], [float(np.mean([med(rr[:, k]) for k in range(20)])), p_(np.abs(rr).mean(1))], [med(s1), p_(s1)]; ok = np.isfinite(city); R["city valuation"] = [med(np.array(city)[ok]), int(ok.sum())]
    for k, v in R.items(): print(k, np.round(v, 4).tolist() if isinstance(v, list) else v)
    json.dump(R, open(OUT_ / "layers_final.json", "w"), indent=1)
if __name__ == "__main__": main()
