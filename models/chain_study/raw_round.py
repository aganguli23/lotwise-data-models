"""Which topics among the 246 raw facts earn their place? (2026-12-16, after the raw facts beat the 28 blends in steps 1 and 2.) 2003 to 2015 sales. Written before any result was seen.
Step 1, judged on its own miss, 2007 to 2015:  out = all raw facts but this topic, in = the direct facts plus this topic alone.
Step 2, judged on its own error, 2008 to 2015: in = the proven list plus this topic of facts about the past sale alone, and all of them. Two random seeds.
A topic stays in a step with research on that step's question, or when one of its tests passes: p under 0.10 after a false discovery correction, same direction in at least 2 of 3 periods. A topic that clearly hurts is
dropped from step 2 whatever its research. Saves err/factors/raw.json"""
from combo import *
from factor_verdict import fdr
PR = json.load(open(OUT_ / "proven.json"))["columns"]["proven only"]; CORE1 = (BASE1 - {9, 14} - set(range(35, 63))) | {64, 68, 69, 70}; ERA = ((2007, 2009), (2010, 2012), (2013, 2015))
def s2job(j):
    n, cols, seed = j; CH.SEED = seed; FULL = FULL4 - set(T4["asis_gap"]); e, z = chain_(step1(W["s1"]), range(2008, 2016), set(cols), FULL); return n, seed, np.abs(e), z
def main():
    prep("_03", 2008, D(2016, 1, 1)); nm = G["names"]; g = [rgrp(x) for x in nm]; tp = list(dict.fromkeys(g)); r1 = {t: {RAW1 + j for j, x in enumerate(g) if x == t} for t in tp}; r2 = {t: {RAW2 + j for j, x in enumerate(g) if x == t} for t in tp}; ALLR = set().union(*r1.values()); print({t: len(v) for t, v in r1.items()}, flush=True)
    V1 = {"direct": CORE1, "all": CORE1 | ALLR, **{"out " + t: (CORE1 | ALLR) - r1[t] for t in tp}, **{"in " + t: CORE1 | r1[t] for t in tp}}
    with mp.get_context("fork").Pool(13, maxtasksperchild=1) as p: p.map(do1, list(V1.values()), chunksize=1)
    y = G["y"]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], G["day"], side="right") + 2003; m = yr >= 2007; E = {n: np.abs(np.mean([h[G["i"]] for h in step1(c)], 0) - y) for n, c in V1.items()}; R = {"step 1": {}, "step 2": {}}; print("step 1: direct", round(100 * E["direct"][m].mean(), 2), "all", round(100 * E["all"][m].mean(), 2), flush=True)
    def tst(worse, better): x = (worse - better); ok = np.isfinite(x) & m; x, q = x[ok], yr[ok]; z = x[np.abs(x) > 1e-12]; return [100 * float(x.mean()), float(wilcoxon(z).pvalue), [100 * float(x[(q >= a) & (q <= b)].mean()) for a, b in ERA if ((q >= a) & (q <= b)).any()]]
    def table(step, T):
        for k in {a for a, _ in T}:
            ks = [x for x in T if x[0] == k]
            for x, q in zip(ks, fdr([T[x][1] for x in ks])): T[x].append(float(q)); T[x].append(bool(T[x][0] > 0 and q < .10 and sum(e > 0 for e in T[x][2]) >= 2))
        for (k, t), v in T.items(): R[step][f"{k} {t}"] = v; print(f"  {step} {k:4s} {t:44s} gain {v[0]:+.2f} q {v[3]:.3f} periods {np.round(v[2], 2).tolist()} {'PASS' if v[4] else ''}", flush=True)
    table("step 1", {**{("out", t): tst(E["out " + t], E["all"]) for t in tp}, **{("in", t): tst(E["direct"], E["in " + t]) for t in tp}})
    W["s1"] = CORE1 | ALLR; jobs = [(n, c, s) for s in (1, 2) for n, c in {"proven": set(PR), "all": set(PR) | set().union(*r2.values()), **{"in " + t: set(PR) | r2[t] for t in tp}}.items()]; O = {}
    with mp.get_context("fork").Pool(5, maxtasksperchild=1) as p:
        for n, s, e, z in p.imap_unordered(s2job, jobs, chunksize=1): O[n, s] = (e, z)
    z = lambda n, k: np.mean([O[n, s][k] for s in (1, 2)], 0); table("step 2", {("in", t): tst(z("proven", 1), z(n, 1)) for t, n in [(t, "in " + t) for t in tp] + [("all raw facts", "all")]})
    print("final miss with step 2:", {n: round(100 * float(np.nanmean(z(n, 0))), 2) for n in ["proven", "all"] + ["in " + t for t in tp]}); json.dump(dict(R, topics={t: [nm[j] for j, x in enumerate(g) if x == t] for t in tp}), open(OUT_ / "raw.json", "w"), indent=1)
if __name__ == "__main__": main()
