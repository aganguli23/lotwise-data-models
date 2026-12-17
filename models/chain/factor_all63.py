"""Should step 2 (evidence) see every fact step 1 sees about the past sale, not only the gap between its price and what those facts suggest? (the user's question, 2026-12-16)
Same data, version and error as factors.py: 2003 to 2015, judged on 2008 to 2015. Run after factors.py. Saves err/factors/all63.json"""
import factors as FA
from factors import *
NOPE = set(range(35, 63))                                                  # the lot profile columns
def job(n):
    e, z = chain_(step1(BASE1), range(G["first"], G["last"] + 1), {"today": None, "all 63 added": set(range(45 + 63)), "the 35 without the lot profile": set(range(45 + 63)) - {45 + c for c in NOPE}, "only the lot profile added": set(range(45)) | {45 + c for c in NOPE}, "all 63, without the 27 differences": set(range(18)) | set(range(45, 45 + 63))}[n]); return n, e, z
def main():
    setup(2008, D(2016, 1, 1)); W63 = np.full((len(A["y"]), 63), np.nan); W63[G["i"]] = G["X"][:, :63]; G["VX"] = W63; names = ["today", "all 63 added", "the 35 without the lot profile", "only the lot profile added", "all 63, without the 27 differences"]
    with mp.get_context("fork").Pool(5) as p: E = {n: (e, z) for n, e, z in p.imap_unordered(job, names)}
    b = E["today"]; R = {}; ix = np.random.default_rng(0)
    for n in names:
        r = R[n] = {}
        for k, t in ((1, "evidence error"), (0, "final miss")):
            f = (lambda v: v) if k else np.abs; x = f(E[n][k]) - f(b[k]); x = x[np.isfinite(x)]; bt = 100 * x[ix.integers(0, len(x), (2000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; r[t] = [100 * float(np.nanmean(f(E[n][k]))), 100 * float(x.mean()), float(np.quantile(bt, .025)), float(np.quantile(bt, .975)), float(wilcoxon(z).pvalue) if len(z) else 1.]
        print(f"{n:38s}", {k: [round(q, 3) for q in v] for k, v in r.items()}, flush=True)
    json.dump(R, open(OUT_ / "all63.json", "w"), indent=1)
if __name__ == "__main__": main()
