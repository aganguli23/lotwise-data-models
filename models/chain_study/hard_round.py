"""A better way to spot sites we will miss badly on, before they sell (the user's request, 2026-12-16). The new model on the cleaned list, 2008 to 2015. Written before any result was seen.
Signals: what is known about the lot, plus how its similar sales behave (how much they disagree, how unlike, far and old they are, how many there are, how much the two copies and step 1's copies disagree).
Methods  range formula, regression on the size of the miss, classifier for big misses (over 75%), straight line model, average rank of the last three
Walk forward: each year is predicted from earlier years only, 2010 to 2015.   CHOOSE the method on 2010 to 2012 by the typical miss of the 90% it keeps.   CONFIRM on 2013 to 2015: the flagged 10% miss by at least 1.25 times
the rest, p under 0.05. Saves err/factors/hard.json"""
from special_round import *
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
def main():
    prep("_clean", 2008, D(2016, 1, 1)); V = versions("_clean")["new, one voice"]; S_ = details(V, range(2008, 2016), (1, 2, 3)); a = np.array(sorted(S_)); B = np.array([S_[k] for k in a]); i = G["i"][a]; e = np.abs(B[:, 0]); w = 100 * np.expm1(e); signed = 100 * np.abs(np.expm1(B[:, 0])); big = signed > 75; d, kn = G["day"][a], G["known"][a]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], d, side="right") + 2003
    sig = B[:, 1:]; lot = G["X"][a][:, [k for k in range(72) if k not in range(35, 63)]]; X = np.column_stack([sig, lot]); Xs = np.column_stack([np.log(sig + .05), A["lbsf"][i], A["ratio"][i], np.log1p(A["lots"][i]), np.log1p(A["units"][i])]); P = {k: np.full(len(a), np.nan) for k in ("range formula", "regression", "classifier", "straight line")}; kw = dict(iterations=250, depth=4, learning_rate=.04, l2_leaf_reg=30, verbose=0, thread_count=4, allow_writing_files=False)
    for v in range(2010, 2016):
        t, n = (kn < D(v, 1, 1) - 90) & (d < D(v, 1, 1)), yr == v; P["range formula"][n] = .278 + .444 * sig[n, 0] + .151 * sig[n, 1] + .233 * sig[n, 5]; P["regression"][n] = np.mean([CatBoostRegressor(random_seed=s, **kw).fit(X[t], np.minimum(e[t], 1.5)).predict(X[n]) for s in range(5)], 0); P["classifier"][n] = np.mean([CatBoostClassifier(random_seed=s, **kw).fit(X[t], big[t]).predict_proba(X[n])[:, 1] for s in range(5)], 0); mu, sd = Xs[t].mean(0), Xs[t].std(0) + 1e-9; P["straight line"][n] = LogisticRegression(C=.1, max_iter=500).fit((Xs[t] - mu) / sd, big[t]).predict_proba((Xs[n] - mu) / sd)[:, 1]
    rk = lambda x: np.argsort(np.argsort(x)) / len(x); P["average of the three"] = np.full(len(a), np.nan)
    for v in range(2010, 2016): n = yr == v; P["average of the three"][n] = np.mean([rk(P[k][n]) for k in ("regression", "classifier", "straight line")], 0)
    R = {}
    def flag(p, m, c):
        f = np.zeros(len(a), bool)
        for v in np.unique(yr[m]): n = np.nonzero(yr == v)[0]; f[n[np.argsort(-p[n])[:int(round(c * len(n)))]]] = True
        return f & m
    for nm, (x, y) in {"2010 to 2012": (2010, 2012), "2013 to 2015": (2013, 2015)}.items():
        m = (yr >= x) & (yr <= y); print(f"\\n{nm}: {m.sum()} sales, typical miss {np.median(signed[m]):.1f}%, big misses {100*big[m].mean():.0f}%")
        for k, p in P.items():
            r = R[f"{nm} {k}"] = {"auc": float(roc_auc_score(big[m], p[m]))}
            for c in (.05, .1, .2, .3): f = flag(p, m, c); g = m & ~f; r[str(c)] = [float(np.median(signed[g])), float(np.median(signed[f])), 100 * float(big[f].sum() / big[m].sum()), 100 * float(big[f].mean()), float(mannwhitneyu(signed[f], signed[g]).pvalue)]
            print(f"  {k:22s} auc {r['auc']:.3f} | " + " | ".join(f"drop {float(c):.0%}: rest {r[str(c)][0]:.1f}%, flagged {r[str(c)][1]:.0f}%, caught {r[str(c)][2]:.0f}%, right {r[str(c)][3]:.0f}%" for c in (.05, .1, .2, .3)), flush=True)
    best = min(P, key=lambda k: R[f"2010 to 2012 {k}"]["0.1"][0]); r = R[f"2013 to 2015 {best}"]["0.1"]; R["chosen"] = [best, bool(r[1] / r[0] >= 1.25 and r[4] < .05)]; print("\\nchosen on 2010 to 2012:", best, "| confirmed on 2013 to 2015:", R["chosen"][1], "ratio", round(r[1] / r[0], 2), "p", round(r[4], 4)); json.dump(R, open(OUT_ / "hard.json", "w"), indent=1)
if __name__ == "__main__": main()
