"""Do the three price filters earn their place? (the user's question, 2026-12-16.) The site list is rebuilt without them (universe_cre.py, LOTWISE_SKIP), then each filter's sales are let back in, one filter at a time,
as training sales and as possible comps, and everything is retrained. Judged on the same sales every time: the ones that pass all filters, 2008 to 2015 (step 1: 2007 to 2015). Agreed version, without value as a building.
Written before any result was seen. A filter stays with ANY one of these:
  data      letting its sales in makes ordinary sales harder to value: the final miss or step 1's miss goes up, p under 0.10 after a false discovery correction over the 6 tests, in at least 2 of 3 periods
  deeds     filter_deeds.py: its dropped sales are far more often not a normal sale in the city's deed records
  research  a study or standard uses this kind of rule
Saves err/factors/filters.json"""
import shutil, subprocess
from factor_verdict import *
V_ = {"today": [], "no 40% of city value rule": ["below_city_value"], "no 10% of borough median rule": ["below_floor"], "no repeat resale rule": ["repeat_resales"], "none of the three": ["below_city_value", "below_floor", "repeat_resales"]}
def tables():
    for k, (n, back) in enumerate(V_.items()):
        t = f"_ft{k}"; q = f"""DROP TABLE IF EXISTS dev_sites{t}; CREATE TABLE dev_sites{t} AS SELECT f.* FROM dev_sites_ft f LEFT JOIN dev_sites_03 o USING (sale_id) WHERE f.usable_for_model AND NOT f.ppbsf_outlier
              AND ((o.usable_for_model AND NOT o.ppbsf_outlier){''.join(f" OR o.exclude_reason = '{b}'" for b in back)}); DROP TABLE IF EXISTS lot_profiles_sites{t}; CREATE TABLE lot_profiles_sites{t} AS SELECT p.* FROM lot_profiles_sites_ft p JOIN dev_sites{t} USING (sale_id); SELECT count(*) FROM dev_sites{t}"""
        print(n, subprocess.run(["psql", "lotwise", "-Atqc", q], capture_output=True, text=True).stdout.strip(), flush=True); shutil.copy(K.CACHE / "err" / "buildings_03.npz", K.CACHE / "err" / f"buildings{t}.npz")
def one(k):
    import factors as FA
    K.TAG = f"_ft{k}"; FA.OUT_ = OUT_ / f"filter_{k}"; FA.OUT_.mkdir(exist_ok=True); setup(2008, D(2016, 1, 1)); H = step1(BASE1 - {9}); e, _ = chain_s(H, range(2008, 2016), FULL2 - {3, 18 + T4["asis_gap"][0]}, FULL4 - set(T4["asis_gap"])); s1 = np.mean([h[G["i"]] for h in H], 0) - G["y"]; return k, {str(A["id"][a]): (float(s1[j]), float(e[j]), int(G["day"][j])) for j, a in enumerate(G["i"])}
def main():
    tables()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as p: E = dict(p.map(one, range(5)))
    ids = [i for i in E[0] if all(i in E[k] for k in E)]; day = np.array([E[0][i][2] for i in ids]); yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], day, side="right") + 2003; ERA = [(2007, 2009), (2010, 2012), (2013, 2015)]; R = {}; tests = []
    for k, n in enumerate(V_):
        for j, w in ((0, "step 1"), (1, "final")):
            a, b = (np.abs(np.array([E[q][i][j] for i in ids])) for q in (k, 0)); t = np.isfinite(a) & np.isfinite(b) & (yr >= 2007); x, y = (a - b)[t], yr[t]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; r = R[f"{n} | {w}"] = dict(n=len(x), log=100 * float(a[t].mean()), typical=100 * float(np.median(np.expm1(a[t]))), change=100 * float(x.mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), p=float(wilcoxon(z).pvalue) if len(z) else 1., eras=[100 * float(x[(y >= s) & (y <= f)].mean()) for s, f in ERA]); 0 < k < 4 and tests.append(r)
    for r, q in zip(tests, fdr([r["p"] for r in tests])): r["q"] = float(q); r["pass"] = bool(q < .10 and r["change"] > 0 and sum(e > 0 for e in r["eras"]) >= 2)
    for n, r in R.items(): print(f"{n:44s} n {r['n']} typical {r['typical']:.1f}% log {r['log']:.2f} change {r['change']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] p {r['p']:.4f} q {r.get('q', 1):.3f} eras {np.round(r['eras'], 2).tolist()} {'PASS' if r.get('pass') else ''}")
    json.dump(R, open(OUT_ / "filters.json", "w"), indent=1)
if __name__ == "__main__": main()
