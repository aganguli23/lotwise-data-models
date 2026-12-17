"""Second step on top of the comps' value: learn log(actual / estimate) from factors the picker never sees. Rolling by year on the discovery
sales (train on earlier years only) to choose, then one confirmation on the Dec 2024+ test sales."""
import numpy as np
from joblib import Parallel, delayed
from error_study import F, K, X, r, te, dy, D, mb, B, cls, miss, pct, wilcoxon
from sklearn.linear_model import HuberRegressor
ix = lambda *n: [K.index(k) for k in n]
BLD = ix("as-is building value vs estimate", "built ratio vs comps", "built SF / buildable SF", "no building (vacant)"); CLS = [j for j, k in enumerate(K) if k.startswith("class:")]
ROLL = ix("assessed value vs estimate", "assessment-ratio value vs estimate", "assessed land share"); OWN = ix("own last sale vs estimate", "years since own last sale", "sold in last 3 years")
SIZE = ix("size vs comps (log BSF)", "FAR vs comps", "frontage vs comps", "lots in the sale"); MKT = ix("borough price trend", "10yr rate change since comps", "age of comps (years)"); OTHER = ix("our estimate ($/BSF)", "neighborhood level vs estimate", "vacant vs comps", "comps disagree (spread)", "distance to comps (km)", "share of comps in same class")
OWNER = [j for j, k in enumerate(K) if k.startswith("owner:")]; SETS = {"building": BLD + CLS, "assessment": ROLL, "own last sale": OWN, "size": SIZE, "market": MKT, "owner type": OWNER, "comp quality": OTHER}

def lin(cols, deg, inter=False):
    def fit(tr):
        Z = X[np.ix_(tr, cols)]; lo, hi = np.nanquantile(Z, .02, 0), np.nanquantile(Z, .98, 0); mu, sd = np.nanmean(np.clip(Z, lo, hi), 0), np.nanstd(np.clip(Z, lo, hi), 0); sd[~(sd > 1e-6)] = 1; gone = ~np.isfinite(mu)          # factor not recorded yet in the training years
        def T(i):
            V = X[np.ix_(i, cols)]; na = ~np.isfinite(V) | gone; z = np.where(na, 0, (np.clip(V, lo, hi) - mu) / sd); p = [z, na[:, np.isnan(X[tr][:, cols]).mean(0) > .02].astype(float)] + [z ** d for d in range(2, deg + 1)]
            if inter:                                  # the building and prior-sale signals can matter more or less by class and by built ratio
                h = np.stack([cls[i] == c for c in ("house", "vacant", "walkup")], 1).astype(float); p += [z[:, [a]] * h for a in range(min(len(cols), 12))]
            return np.hstack(p)
        m = HuberRegressor(epsilon=1.2, alpha=3., max_iter=2000).fit(T(tr), r[tr]); return lambda i: m.predict(T(i))
    return fit

def tree(cols, seeds=4, **kw):
    def fit(tr):
        from catboost import CatBoostRegressor
        ms = [CatBoostRegressor(loss_function="MAE", iterations=350, depth=4, learning_rate=.04, l2_leaf_reg=20, random_seed=s, verbose=0, thread_count=2, **kw).fit(X[np.ix_(tr, cols)], r[tr]) for s in range(seeds)]
        f = lambda i: np.mean([m.predict(X[np.ix_(i, cols)]) for m in ms], 0); f.ms = ms; return f
    return fit

yr = 365.25; cuts = [(a, a + yr) for a in np.arange(dy[D].min() + 2 * yr, dy[D].max(), yr)]
def rolling(fit):
    e = np.full(len(F), np.nan)
    for a, b in cuts: tr, va = D[dy[D] < a - 90], D[(dy[D] >= a) & (dy[D] < b)]; e[va] = r[va] - fit(tr)(va)
    return e
def run(nm, fit):
    e = rolling(fit); t = np.nonzero(te)[0]; f = fit(D); return nm, e, r[t] - f(t), f

def main():
    U = sum(SETS.values(), []); C = [("building, straight lines", lin(BLD + CLS, 1)), ("building, squares", lin(BLD + CLS, 2)), ("building, cubes", lin(BLD + CLS, 3))]
    C += [(f"{k} only, trees", tree(v)) for k, v in SETS.items()]
    C += [("everything, straight lines", lin(U, 1)), ("everything, squares", lin(U, 2)), ("everything, squares + by class", lin(U, 2, True)), ("everything, trees", tree(U))]
    C += [(f"everything but {k}, trees", tree([j for j in U if j not in v])) for k, v in SETS.items()]
    res = Parallel(6, prefer='threads')(delayed(run)(*c) for c in C)
    N = {x[0]: x for x in res}; a, b_ = N["everything, straight lines"], N["everything, trees"]; res.append(("everything, lines + trees averaged", (a[1] + b_[1]) / 2, (a[2] + b_[2]) / 2, None))
    t = np.nonzero(te)[0]; va = np.isfinite(res[0][1]); m2 = mb[t]; b, bt = np.abs(r[va]), np.abs(r[t])
    print(f"{'':34s} VALIDATION n={va.sum()} miss, mean err | TEST n={len(t)} miss, mean err, lean, p | MN+BK n={m2.sum()} miss, mean err, p")
    print(f"{'now':34s} {miss(r[va]):.1f} {b.mean():.4f} | {miss(r[t]):.1f} {bt.mean():.4f} {pct(np.median(-r[t])):+.1f} | {miss(r[t][m2]):.1f} {bt[m2].mean():.4f}")
    for nm, e, et, _ in res:
        a, at = np.abs(e[va]), np.abs(et); print(f"{nm:34s} {miss(e[va]):.1f} {a.mean():.4f} | {miss(et):.1f} {at.mean():.4f} {pct(np.median(-et)):+.1f} p={wilcoxon(at, bt).pvalue:.1g} | {miss(et[m2]):.1f} {at[m2].mean():.4f} p={wilcoxon(at[m2], bt[m2]).pvalue:.1g}")
    best = min(res, key=lambda x: np.abs(x[1][va]).mean()); print("\nchosen on validation:", best[0]); et = best[2]
    for g in ("house", "vacant", "garage", "walkup", "industrial", "retail", "mixed"): m = cls[t] == g; print(f"  {g:10s} n={m.sum():4d} miss {miss(r[t][m]):.1f} -> {miss(et[m]):.1f}")
    for g in sorted(set(B)): m = B[t] == g; print(f"  {g:13s} n={m.sum():4d} miss {miss(r[t][m]):.1f} -> {miss(et[m]):.1f}  lean {pct(np.median(-r[t][m])):+.0f} -> {pct(np.median(-et[m])):+.0f}")
    print("  within 25%%: %.0f%% -> %.0f%%" % (100 * (np.expm1(np.abs(r[t])) <= .25).mean(), 100 * (np.expm1(np.abs(et)) <= .25).mean()), "| error variance explained on test %.0f%%" % (100 * (1 - (et ** 2).sum() / (r[t] ** 2).sum())))
    for nm, e, et2, _ in (best,):
        from scipy.stats import spearmanr
        c = sorted(((abs(spearmanr(X[va, j], np.abs(e[va]), nan_policy="omit")[0]), K[j], spearmanr(X[va, j], np.abs(e[va]), nan_policy="omit")[0], spearmanr(X[va, j], e[va], nan_policy="omit")[0]) for j in range(len(K)) if np.nanstd(X[va, j]) > 0 and np.isfinite(X[va, j]).sum() > 200), reverse=True)
        print("still linked to the size of the error after the fix (validation):", ", ".join(f"{k} {s:+.2f}" for _, k, s, _ in c[:9])); c.sort(key=lambda x: -abs(x[3])); print("still linked to its direction:", ", ".join(f"{k} {d:+.2f}" for _, k, _, d in c[:6]))
    for nm, _, _, f in res:
        if nm == "everything, trees": im = np.mean([m.get_feature_importance() for m in f.ms], 0); print("what the trees use:", ", ".join(f"{K[U[j]]} {im[j]:.0f}%" for j in np.argsort(-im)[:12]))

if __name__ == "__main__": main()
