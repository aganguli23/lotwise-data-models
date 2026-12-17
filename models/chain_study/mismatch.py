"""Sites where the sale record and the lot file disagree on land size by over 25% are left out. Does that earn its place? (the user's question, 2026-12-16.) Against no limit at all: the dropped sites are let back in as
training sales and possible comps, and everything is retrained. Judged on the same sales both times, the ones that pass, 2008 to 2015 (step 1: 2007 to 2015). Outlier limit 3, agreed version, without value as a building,
3 random seeds. Written before any result was seen. The filter stays if the final miss or step 1's miss goes up without it, p under 0.10 (two tests, false discovery correction), in at least 2 of 3 periods, or if a
source supports it. Also reported: how well the dropped sites themselves are valued. Saves err/factors/mismatch.json"""
import filters as FI
from filters import *
def build():
    for t, w in (("_mm0", "o.sale_id IS NOT NULL"), ("_mm1", "true")):
        q = f"DROP TABLE IF EXISTS dev_sites{t}; CREATE TABLE dev_sites{t} AS SELECT f.* FROM dev_sites_ftc f LEFT JOIN dev_sites_03 o USING (sale_id) WHERE f.usable_for_model AND NOT f.ppbsf_outlier AND {w}; DROP TABLE IF EXISTS lot_profiles_sites{t}; CREATE TABLE lot_profiles_sites{t} AS SELECT p.* FROM lot_profiles_sites_ftc p JOIN dev_sites{t} USING (sale_id); SELECT count(*) FROM dev_sites{t}"
        print(t, subprocess.run(["psql", "lotwise", "-Atqc", q], capture_output=True, text=True).stdout.strip(), flush=True); shutil.copy(K.CACHE / "err" / "buildings_03.npz", K.CACHE / "err" / f"buildings{t}.npz")
def two(k):
    import factors as FA
    K.TAG = f"_mm{k}"; FA.OUT_ = OUT_ / f"mismatch_{k}"; FA.OUT_.mkdir(exist_ok=True); setup(2008, D(2016, 1, 1)); H = step1(BASE1 - {9}); e, _ = chain_s(H, range(2008, 2016), FULL2 - {3, 18 + T4["asis_gap"][0]}, FULL4 - set(T4["asis_gap"])); s1 = np.mean([h[G["i"]] for h in H], 0) - G["y"]; return k, {str(A["id"][a]): (float(s1[j]), float(e[j]), int(G["day"][j])) for j, a in enumerate(G["i"])}
def main():
    from concurrent.futures import ProcessPoolExecutor
    build()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as p: E = dict(p.map(two, range(2)))
    ids = [i for i in E[0] if i in E[1]]; day = np.array([E[0][i][2] for i in ids]); yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], day, side="right") + 2003; R = {}; Tt = []
    for j, w in ((0, "step 1"), (1, "final")):
        a, b = (np.abs(np.array([E[q][i][j] for i in ids])) for q in (1, 0)); t = np.isfinite(a) & np.isfinite(b) & (yr >= 2007); x, y = (a - b)[t], yr[t]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; R[w] = r = dict(n=len(x), with_filter=100 * float(b[t].mean()), without=100 * float(a[t].mean()), change=100 * float(x.mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), p=float(wilcoxon(z).pvalue), eras=[100 * float(x[(y >= s) & (y <= f)].mean()) for s, f in ((2007, 2009), (2010, 2012), (2013, 2015))]); Tt.append(r)
    for r, q in zip(Tt, fdr([r["p"] for r in Tt])): r["q"] = float(q); r["pass"] = bool(q < .10 and r["change"] > 0 and sum(e > 0 for e in r["eras"]) >= 2)
    new = np.abs(np.array([E[1][i][1] for i in E[1] if i not in E[0]])); new = new[np.isfinite(new)]; R["dropped sites themselves"] = dict(n=len(new), log=100 * float(new.mean()), typical=100 * float(np.median(np.expm1(new))))
    for k, v in R.items(): print(k, {a: (np.round(b, 3).tolist() if isinstance(b, list) else round(b, 4)) for a, b in v.items()}, flush=True)
    json.dump(R, open(OUT_ / "mismatch.json", "w"), indent=1)
if __name__ == "__main__": main()
