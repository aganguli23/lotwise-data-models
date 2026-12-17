"""Which lots will sell at an odd price? Predicted before the sale from everything known about the lot (the user's design, 2026-12-16): 280 or so facts, never the price. The riskiest 6% of each year are flagged as special
sites for a professional. Walk forward: each year is predicted from earlier years only. An odd price is what the wider filter calls odd (far out of line with the 15 most similar earlier sales)."""
from combo2 import *
def flags(years, share=.06):
    """(flagged, predicted risk) for every sale of these years. Needs prep() of a list with the odd ones marked"""
    from catboost import CatBoostClassifier
    from sklearn.ensemble import ExtraTreesClassifier
    odd, d = G["odd"][G["i"]], G["day"]; kn = np.maximum(d, A["permit"][G["i"]]); X = np.nan_to_num(G["X"][:, [k for k in range(G["X"].shape[1]) if k not in range(35, 63)]], nan=-9); p = np.full(len(d), np.nan); f = np.zeros(len(d), bool); rk = lambda x: np.argsort(np.argsort(x)) / len(x)
    for v in years:
        t, m = (kn < D(v, 1, 1) - 90), (d >= D(v, 1, 1)) & (d < D(v + 1, 1, 1)); a = np.mean([CatBoostClassifier(iterations=400, depth=6, learning_rate=.03, l2_leaf_reg=10, random_seed=s, verbose=0, thread_count=6, allow_writing_files=False).fit(X[t], odd[t]).predict_proba(X[m])[:, 1] for s in range(2)], 0); b = ExtraTreesClassifier(600, min_samples_leaf=5, max_features=.3, class_weight="balanced", n_jobs=6, random_state=0).fit(X[t], odd[t]).predict_proba(X[m])[:, 1]; r = (rk(a) + rk(b)) / 2; p[m] = r; i = np.nonzero(m)[0]; f[i[np.argsort(-r)[:int(round(share * len(i)))]]] = True
    return f, p
def main():
    from sklearn.metrics import roc_auc_score
    prep("_od0~_od2", 2008, D(2016, 1, 1)); ys = range(2008, 2016); f, p = flags(ys); m = np.isfinite(p); o = G["odd"][G["i"]]; e = np.mean([h[G["i"]] for h in step1(__import__("combo_c").versions("x")["new, one voice"]["s1"])], 0) - G["y"]; w = 100 * np.abs(np.expm1(e)); md = lambda q: round(float(np.median(w[q & np.isfinite(w)])), 1)
    print("2008 to 2015:", m.sum(), "sales, odd", round(100 * o[m].mean(), 1), "% | chance an odd one is ranked above an ordinary one", round(roc_auc_score(o[m], p[m]), 3)); print("flagged 6%:", f.sum(), "| of them really odd", round(100 * o[f].mean()), "% | odd ones caught", round(100 * (o & f).sum() / o[m].sum()), "%"); print("step 1 typical miss: all", md(m), "| not flagged", md(m & ~f), "| flagged", md(f), "| if odd ones could be known", md(m & ~o))
if __name__ == "__main__": main()
