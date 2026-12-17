"""Step 2 with only the factors that have proof (the user's rule, 2026-12-16): a factor stays with research or a low p value, everything else goes. Then that list against the others.
Written before any result was seen. 2003 to 2015 sales, judged on 2008 to 2015, agreed version, without value as a building.
  data      out: without it, step 2's error rises. in: added to price against fundamentals and age of sale alone, step 2's error falls. Either one with p under 0.10 after a false discovery correction over all
            factors, in the same direction in at least 2 of 3 periods (2008 to 2009, 2010 to 2012, 2013 to 2015)
  research  a source says it bears on whether a past sale can be TRUSTED. A source that only says it moves price does not count here
  obvious   price against fundamentals and age of sale
LISTS     today, everything, the redundancy round's list, the proven list. Each averaged over 5 random seeds. Saves err/factors/proven.json"""
from evidence_round import *
from factor_verdict import fdr
TRUST = {"price vs fundamentals", "price vs neighborhood", "price vs city value", "price vs own last sale", "sale: own last sale", "sale: lots in sale", "sale: buildable size", "sale: land size", "sale: borough", "sale: latitude and longitude", "sale: neighborhood price level", "sale: city valuation", "sale: building class", "sale: sale date", "sale: who sold it", "age of sale"}
ALL = set(range(NV + 68)) - GONE
J0 = {}
def ver(j):
    n, cols, seed = j; cols = sorted(cols); f = OUT_ / f"pr_{hashlib.md5(str((cols, seed)).encode()).hexdigest()[:14]}.pkl"
    if f.exists(): return n, seed, *pickle.load(open(f, "rb"))
    cut = sorted(set(range(NV + 68)) - set(cols)); names_ = J0.get(tuple(cols)) if seed == 0 else None                  # the evidence round already trained "everything without X"
    if names_ and names_.exists(): return n, seed, *pickle.load(open(names_, "rb"))
    CH.SEED = seed; e, z = chain_(step1(BASE1 - {9}), range(2008, 2016), set(cols), FULL4 - set(T4["asis_gap"])); pickle.dump((e, z), open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f); return n, seed, e, z
def run_(jobs):
    out = {}
    with mp.get_context("fork").Pool(5, maxtasksperchild=2) as p:
        for n, s, e, z in p.imap_unordered(ver, jobs, chunksize=1): out[n, s] = (e, z)
    return out
def main():
    setup(2008, D(2016, 1, 1)); wide(); S = spec(); J = json.load(open(OUT_ / "evidence.json")); copy = J["copies"]; cut0 = {x for n in copy for x in S[n]}; names = [n for n in S if n not in copy and not set(S[n]) <= GONE]; start = ALL - cut0; base = {0, 15}; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], G["day"], side="right") + 2003
    for n, cut in [("start", [x for m in copy for x in S[m]])] + [(n, [x for m in copy for x in S[m]] + list(S[n])) for n in names]: J0[tuple(sorted(ALL - set(cut)))] = OUT_ / f"er2_{G['last']}_{hashlib.md5(str(sorted(cut)).encode()).hexdigest()[:12]}.pkl"
    print("already trained:", sum(f.exists() for f in J0.values()), "of", len(J0), flush=True)
    R1 = run_([("start", start, 0), ("base", base, 0)] + [("out " + n, start - set(S[n]), 0) for n in names] + [("in " + n, base | set(S[n]), 0) for n in names if not set(S[n]) <= base]); T = {}
    for k in ("out", "in"):
        fs = [n for n in names if (f"{k} {n}", 0) in R1]; ps = []
        for n in fs:
            a, b = (R1[f"out {n}", 0][1], R1["start", 0][1]) if k == "out" else (R1["base", 0][1], R1[f"in {n}", 0][1]); x = a - b; ok = np.isfinite(x); x, y = x[ok], yr[ok]; z = x[np.abs(x) > 1e-12]; er = [float(x[(y >= s) & (y <= f)].mean()) for s, f in ((2008, 2009), (2010, 2012), (2013, 2015))]; T[k, n] = [100 * float(x.mean()), er, float(wilcoxon(z).pvalue) if len(z) > 20 else 1.]; ps.append(T[k, n][2])
        for n, q in zip(fs, fdr(ps)): T[k, n].append(float(q))
    good = lambda t: t[0] > 0 and t[3] < .10 and sum(e > 0 for e in t[1]) >= 2; keep, why = [], {}
    for n in names:
        w = [k for k in ("out", "in") if (k, n) in T and good(T[k, n])]; w = (["data " + " and ".join(w)] if w else []) + (["research"] if n in TRUST else []); why[n] = w; w and keep.append(n)
        print(f"  {n:38s}", " | ".join(f"{k} {T[k, n][0]:+.2f} q {T[k, n][3]:.3f} {sum(e > 0 for e in T[k, n][1])}/3" for k in ("out", "in") if (k, n) in T), "->", ", ".join(w) or "OUT", flush=True)
    proven = {x for n in keep for x in S[n]} - GONE; L_ = {"today": set(range(NV)) - GONE, "everything": start, "redundant ones out": ALL - set(J["columns out"]), "proven only": proven}; print({k: len(v) for k, v in L_.items()}, flush=True)
    R2 = run_([(k, v, s) for k, v in L_.items() for s in range(1, 6)]); f_ = {k: np.mean([np.abs(R2[k, s][0]) for s in range(1, 6)], 0) for k in L_}; z_ = {k: np.mean([R2[k, s][1] for s in range(1, 6)], 0) for k in L_}; O = {}
    for b in ("today", "everything"):
        for k in L_:
            for m, t in ((z_, "step 2 error"), (f_, "final miss")): x = (m[k] - m[b]); x = x[np.isfinite(x)]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); nz = x[np.abs(x) > 1e-12]; O[f"{k} | {t} | against {b}"] = r = [100 * float(np.nanmean(m[k])), 100 * float(x.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(nz).pvalue) if len(nz) else 1.]; k != b and print(f"{k:20s} {t:13s} against {b:11s} {r[0]:.2f} change {r[1]:+.2f} [{r[2]:+.2f}, {r[3]:+.2f}] p {r[4]:.4f}", flush=True)
    json.dump(dict(tests={f"{k} {n}": v for (k, n), v in T.items()}, why=why, keep=keep, columns={k: sorted(v) for k, v in L_.items()}, lists=O), open(OUT_ / "proven.json", "w"), indent=1)
if __name__ == "__main__": main()
