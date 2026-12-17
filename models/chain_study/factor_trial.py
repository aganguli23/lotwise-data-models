"""The frozen factor list against today's list: first on 2003 to 2015, then once on 2016 to 2024 (2026-12-16). Both retrained from scratch, same agreed version. Installs nothing.
List A: every factor that passed. List B: list A without the ones flagged as harmful. Saves err/factors/trial.json and trial.npz"""
from factor_verdict import *
def lists():
    V = {int(k): v for k, v in json.load(open(OUT_ / "verdict.json")).items()}; out = {}
    for name in ("A", "B"):
        drop = lambda s, f: V[s][f]["pass"] is False or (name == "B" and V[s][f]["harm"] and not V[s][f]["obvious"]); new = lambda s, f: V[s][f].get("new") and V[s][f]["pass"]
        c1 = {c for f, cs in ONE_.items() if not drop(1, f) for c in cs} | {c for f, cs in CAND1.items() if new(1, f) for c in cs}; gone4 = {c for f, cs in T4.items() if drop(4, f) for c in cs}
        c2 = {k for k, f in enumerate(VN) if not drop(2, f)} | {18 + c for c in range(27) if c not in gone4} | {c for f, cs in CAND2.items() if new(2, f) for c in cs}; c4 = (FULL4 - gone4) | {c for f, cs in CAND4.items() if new(4, f) for c in cs}
        if name == "B" and V[2]["27 differences from the lot"]["harm"]: c2 -= set(range(18, 45))
        # value as a building is scrapped by the user (2026-12-16), whatever its tests say: out of step 1, the price against it out of step 2, its gap out of steps 2 and 4
        g = T4["asis_gap"]; c1 -= {9}; c2 -= {3, *(18 + c for c in g)}; c4 -= set(g); assert not (c1 & {9} or c2 & {3, 18 + g[0]} or c4 & set(g))
        out[name] = dict(c1=c1, c2=c2, c4=c4)
    return out
def go(j):
    n, s = j; H = step1(s.get("c1", BASE1)); e, z = chain_(H, range(G["first"], G["last"] + 1), s.get("c2"), s.get("c4"), key=not s); return n, np.mean([h[G["i"]] for h in H], 0) - A["y"][G["i"]], e, z
def main():
    LS = lists(); J_ = {"today": {}, **LS}; J_ = {k: s for k, s in J_.items() if k != "B" or LS["B"] != LS["A"]}; OUT = {"lists": {k: {a: sorted(b) for a, b in s.items()} for k, s in LS.items()}}; Z = {}
    print({k: {a: len(b) for a, b in s.items()} for k, s in LS.items()})
    for tag, first, end in (("2008 to 2015", 2008, D(2016, 1, 1)), ("2016 to 2024", 2016, D(2025, 1, 1))):
        setup(first, end); d, ar = G["day"], G["ar"]
        with mp.get_context("fork").Pool(3) as p: E = {n: r for n, *r in p.imap_unordered(go, list(J_.items()), chunksize=1)}
        t = (d >= D(first, 1, 1)) & np.all([np.isfinite(r[1]) for r in E.values()], 0); yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], d, side="right") + 2003; ape = lambda e: 100 * float(np.median(np.abs(np.expm1(e)))); b = E["today"][1]; print("\n" + tag, int(t.sum()), "sales"); O = OUT[tag] = {"sales": int(t.sum())}
        if first == 2016:
            q = np.load(K.CACHE / "err" / "final_test.npz")["agreed version"][:len(b)]; print("same as the earlier test of the agreed version: largest difference", float(np.nanmax(np.abs(q - b)[t])))
        for n, (own, e, _) in E.items():
            x = np.abs(e[t]) - np.abs(b[t]); bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); nz = x[np.abs(x) > 1e-12]; r = O[n] = dict(typical=ape(e[t]), average=100 * float(np.abs(np.expm1(e[t])).mean()), log=100 * float(np.abs(e[t]).mean()), change=100 * float(x.mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), p=float(wilcoxon(nz).pvalue) if len(nz) else 1., step1=ape(own[t]), areas={AREAS[k]: [int((t & (ar == k)).sum()), ape(e[t & (ar == k)])] for k in range(3)}, years={int(v): ape(e[t & (yr == v)]) for v in np.unique(yr[t])}); Z[f"{tag} {n}"] = e
            print(f"  {n:6s} typical miss {r['typical']:.1f}%  log {r['log']:.2f}  change {r['change']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] p {r['p']:.3f} | step 1 alone {r['step1']:.1f}% | {({k: round(v[1], 1) for k, v in r['areas'].items()})} | {({k: round(v, 1) for k, v in r['years'].items()})}", flush=True)
    json.dump(OUT, open(OUT_ / "trial.json", "w"), indent=1); np.savez(OUT_ / "trial.npz", **Z)
if __name__ == "__main__": main()
