"""How much of a small difference is luck? The same full model as factors.py, with only the random seed of step 2 changed (2026-12-16). Saves err/factors/seeds.json"""
from factors import *
def job(s):
    old = CH.noise_fit
    def fit(ids, pair=False, k=30):
        r = rows(ids); o = np.lexsort((F["X"][r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; pos = np.arange(len(r)) - np.searchsorted(b, b); r = r[pos < k]; e = F["a"][F["s"][r]] - F["y"][r] - F["D"][r, 0]; w = 1 / np.minimum(F["n"][F["s"][r]], k); from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=250, depth=4, learning_rate=.05, l2_leaf_reg=30, loss_function="RMSE", random_seed=s, verbose=0, thread_count=3, allow_writing_files=False).fit(CH.seen(r, pair), np.log(np.abs(e) + .05), sample_weight=w)
    CH.noise_fit = fit; e, z = chain_(step1(BASE1), range(2008, 2016)); return s, e, z
def main():
    setup(2008, D(2016, 1, 1))
    with mp.get_context("fork").Pool(3) as p: R = {s: (e, z) for s, e, z in p.imap_unordered(job, range(8), chunksize=1)}
    m = {s: [round(100 * float(np.nanmean(np.abs(e))), 2), round(float(np.nanmean(z)), 4)] for s, (e, z) in R.items()}; v = np.array([x[0] for x in m.values()]); A_ = np.mean([np.abs(e) for e, _ in R.values()], 0); print(m, "| final miss: mean", v.mean().round(2), "sd", v.std(ddof=1).round(2), "range", v.min(), v.max(), "| evidence error sd %", round(100 * float(np.std([x[1] for x in m.values()], ddof=1) / np.mean([x[1] for x in m.values()])), 3)); json.dump(m, open(OUT_ / "seeds.json", "w"))
if __name__ == "__main__": main()
