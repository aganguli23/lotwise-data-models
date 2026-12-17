"""All 246 facts themselves instead of the 28 (step 1) and 40 (step 4) blends: in each step alone, then everywhere (the user's rule, 2026-12-16: if all 246 wins across everything on accuracy, use it in all steps).
2003 to 2015 sales, judged on 2008 to 2015, agreed version, without value as a building. Written before any result was seen.
  step 1    the 246 facts replace the 28 blends      step 2    the past sale's 246 facts are added      step 4    246 separate gaps replace the profile gap
WINS      all 246 wins only if the final miss is lower than today's in every step alone AND everywhere, and everywhere beats both today's and the best one voice version with p under 0.05
Saves err/factors/all246.json"""
from gap_round import *
def job(j):
    k, s = j; VS, ys, H1 = W["all"]; h, kind, r2 = VS[k]; CH.SEED = s; return k, s, np.abs(chain4(h, ys, kind, r2, tag=f"_{int(h is H1)}{int(r2 is not None)}s{s}")[0])
def main():
    FA.OUT_ = OUT_ / "all246"; FA.OUT_.mkdir(exist_ok=True); setup(2008, D(2016, 1, 1)); Z = A["Z"].astype(float); G["X"] = np.hstack([G["X"], Z[G["i"]]]); n0 = G["X"].shape[1] - Z.shape[1]; today = BASE1 - {9}; raw = (today - set(range(35, 63))) | set(range(n0, n0 + Z.shape[1])); ys = range(2008, 2016)
    with mp.get_context("fork").Pool(2) as p: p.map(do1, [today, raw])
    H0, H1 = step1(today), step1(raw); E = {}
    global VS; VS = {"today": (H0, "today", None), "step 1 only": (H1, "today", None), "step 2 only": (H0, "today", Z), "step 4 only": (H0, "all 246", None), "everywhere": (H1, "all 246", Z), "one voice": (H0, "one voice", None), "one voice, log": (H0, "one voice, log", None), "246 in steps 1 and 2, one voice in 4": (H1, "one voice", Z)}; first = ["today", "step 1 only", "step 2 only", "everywhere"]; W["all"] = (VS, ys, H1); e3 = {}
    for names in (first, [k for k in VS if k not in first]):
        with mp.get_context("fork").Pool(5, maxtasksperchild=1) as p:
            for k, s, e in p.imap_unordered(job, [(k, s) for s in (1, 2, 3) for k in names], chunksize=1): e3[k, s] = e; print("done", k, s, flush=True)
    for k in VS: E[k] = np.mean([e3[k, s] for s in (1, 2, 3)], 0)
    y = G["y"]; s1 = {n: np.abs(np.mean([h[G["i"]] for h in H], 0) - y) for n, H in (("28", H0), ("246", H1))}; R = {}
    def cmp(a, b): t = np.isfinite(a) & np.isfinite(b) & (G["day"] >= D(2008, 1, 1)); x = (a - b)[t]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; return [100 * float(a[t].mean()), 100 * float(x.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(z).pvalue) if len(z) else 1., 100 * float(np.median(np.expm1(a[t])))]
    R["step 1 by itself, 246 against 28"] = cmp(s1["246"], s1["28"])
    for b in ("today", "one voice", "one voice, log"):
        for k in E: R[f"{k} against {b}"] = cmp(np.abs(E[k]), np.abs(E[b]))
    for k, v in R.items(): print(f"{k:60s} log {v[0]:.2f} change {v[1]:+.2f} [{v[2]:+.2f}, {v[3]:+.2f}] p {v[4]:.4f} typical {v[5]:.1f}%", flush=True)
    json.dump(R, open(OUT_ / "all246.json", "w"), indent=1)
if __name__ == "__main__": main()
