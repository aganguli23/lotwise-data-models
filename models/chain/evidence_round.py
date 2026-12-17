"""Second round for step 2, the evidence step (the user's rule, 2026-12-16): start with everything in, take out only what is proven redundant. Rules written before any result was seen.

SCRAPPED  value as a building: the user took it out of the model on 2026-12-16, so this round runs without it everywhere (step 1, the price against it, the gap).
START     what step 2 sees today (18 facts of the sale, 22 gaps to the lot and 5 log copies), plus all 63 facts step 1 knows about the sale, plus who sold it, split zoning and the zoning type. 2003 to 2015 sales only.
REDUNDANT a factor comes out only if one of these holds:
  copy    it is the same number as another input (checked on the data: every value equal)
  tested  without it, retrained, the error of step 2 rises by less than MARGIN even at the top of the 95% range, AND the final value gets no worse in the same sense (top of the range under MARGIN_F).
          Not finding an effect is not enough: the test has to rule an effect out
MARGIN    0.25% of step 2's own error. MARGIN_F 0.25 points of 100 in the average log miss of the final value (it is about 46 on these years)
TOGETHER  factors can be redundant one at a time because they cover for each other. So all that pass are taken out together and tested again with the same margins. If that fails, the half that mattered most goes back
          in, until the set passes
Saves err/factors/evidence.json"""
import hashlib
from factors import *
MARGIN, MARGIN_F = .0025, .25; NV = 18 + len(SIM); GONE = {3, 18 + T4["asis_gap"][0], NV + 9}
def spec():
    """name: columns of what step 2 sees"""
    s = {n: (k,) for k, n in enumerate(VN)}; s |= {f"gap: {k}": tuple(18 + c for c in cs) for k, cs in T4.items()}; s |= {f"sale: {n}": tuple(NV + c for c in cs) for n, cs in ONE_.items()}; b = NV + 63
    return s | {"sale: split zoning lot": (b,), "sale: who sold it": (b + 1, b + 2), "sale: zoning type": (b + 3, b + 4)}
def wide():
    W63 = np.full((len(A["y"]), 63), np.nan); W63[G["i"]] = G["X"][:, :63]; v = G["VX"]; G["VX"] = np.column_stack([W63, v[:, :5]])
def job(j):
    n, cut = j; cut = sorted(cut); f = OUT_ / f"er2_{G['last']}_{hashlib.md5(str(cut).encode()).hexdigest()[:12]}.pkl"
    if f.exists(): return n, *pickle.load(open(f, "rb"))
    e, z = chain_(step1(BASE1 - {9}), range(G["first"], G["last"] + 1), set(range(NV + 68)) - set(cut) - GONE, FULL4 - set(T4["asis_gap"])); pickle.dump((e, z), open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f); return n, e, z
def many(jobs):
    with mp.get_context("fork").Pool(5, maxtasksperchild=2) as p: return {n: (e, z) for n, e, z in p.imap_unordered(job, jobs, chunksize=1)}
def cmp(a, b):
    """(change of step 2's error in % of it, its 95% range, p; change of the final miss in points of 100, its 95% range, p)"""
    out = []
    for k, f in ((1, lambda v: v), (0, np.abs)):
        x = f(a[k]) - f(b[k]); ok = np.isfinite(x); x = x[ok]; u = 100 / np.nanmean(b[1]) if k else 100; bt = u * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; out.append([u * float(x.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(z).pvalue) if len(z) else 1.])
    return out
passes = lambda c: c[0][2] < 100 * MARGIN and c[1][2] < MARGIN_F
def main():
    setup(2008, D(2016, 1, 1)); wide(); S = spec(); E = np.hstack
    # copies: the same number twice. Facts of the sale against the 63
    c = np.arange(len(A["y"])); V1 = {"lots in sale": A["lots"], "size": A["lbsf"], "density": A["far"], "built ratio": A["ratio"], "vacant": (A["cls"] == "vacant").astype(float), "homes": A["units"], "Manhattan": (A["boro"] == "Manhattan").astype(float), "Brooklyn": (A["boro"] == "Brooklyn").astype(float)}; W63 = G["VX"][:, :63]; have = G["i"]; copy = {}
    for n, v in V1.items():
        for k in range(63):
            if np.allclose(v[have], W63[have, k], atol=1e-9): copy[n] = next(m for m, cs in ONE_.items() if k in cs); break
    print("copies:", copy, flush=True); cut0 = [x for n in copy for x in S[n]]; R = {"copies": copy}
    b0 = many([("today", set(range(NV, NV + 68))), ("everything", []), ("everything without the copies", cut0)]); base = b0["everything without the copies"]; R["against everything"] = {n: cmp(b0[n], b0["everything"]) for n in b0}; R["everything against today"] = cmp(base, b0["today"]); print({n: (round(float(np.nanmean(v[1])), 4), round(100 * float(np.nanmean(np.abs(v[0]))), 2)) for n, v in b0.items()}); print("everything against today:", np.round(R["everything against today"], 3).tolist(), flush=True)
    left = [n for n in S if n not in copy and not set(S[n]) <= GONE]; T = many([(n, cut0 + list(S[n])) for n in left]); one = {n: cmp(T[n], base) for n in left}; R["one"] = one
    for n, v in sorted(one.items(), key=lambda t: -t[1][0][0]): print(f"  without {n:34s} step 2 {v[0][0]:+.2f}% [{v[0][1]:+.2f}, {v[0][2]:+.2f}] p {v[0][3]:.3f} | final {v[1][0]:+.2f} [{v[1][1]:+.2f}, {v[1][2]:+.2f}] {'redundant alone' if passes(v) else ''}", flush=True)
    out = sorted([n for n in left if passes(one[n])], key=lambda n: one[n][0][2]); R["rounds"] = []
    while out:
        r = cmp(many([("set", cut0 + [x for n in out for x in S[n]])])["set"], base); R["rounds"].append([list(out), r, passes(r)]); print(f"together, {len(out)} out: step 2 {r[0][0]:+.2f}% [{r[0][1]:+.2f}, {r[0][2]:+.2f}] | final {r[1][0]:+.2f} [{r[1][1]:+.2f}, {r[1][2]:+.2f}]", "passes" if passes(r) else "fails: half go back in", flush=True)
        if passes(r): break
        out = out[: len(out) // 2]
    R["out"] = out; R["columns out"] = sorted(cut0 + [x for n in out for x in S[n]]); R["kept"] = [n for n in left if n not in out]; print("OUT:", out, "\nKEPT:", len(R["kept"]), R["kept"]); json.dump(R, open(OUT_ / "evidence.json", "w"), indent=1)
if __name__ == "__main__": main()
