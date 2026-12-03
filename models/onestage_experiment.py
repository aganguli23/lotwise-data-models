"""Experiment: one big regression instead of the two-stage comp picker.

Same train and test sales as v1 (k-means 12 gate + regression comp weights, newest 20% held out).
1. Factors: every lot profile column (360, one hot categories, skewed ones log1p) for the site, plus its sale facts known
   at valuation time (log BSF, max FAR, MIH, lots in sale, vacant, log frontage, subway distance, log pedestrian count,
   sale date, log of its neighborhood's median $/BSF over the prior 24 months).
2. Full OLS on the training sales, keep the factors with p < 0.05.
3. Refit OLS on only those factors (the one-stage model) and predict the test sales.
Y is the same as v1: log of the site's sale $/BSF divided by its neighborhood multiplier.

  cd lotwise/final_simple/api && LOTWISE_DATABASE_URL=postgresql:///lotwise_simple ../models/.venv/bin/python ../models/onestage_experiment.py
"""
import json
import math
import multiprocessing as mp
import statistics
import sys

import numpy as np
from scipy import linalg, stats

import train_simple_picker as T

FC, db, LP = T.FC, T.db, T.LP
PCA_LOG = set(json.load(open(T.MODEL_STORE / "lot_pca.json"))["log_columns"]) \
    if (T.MODEL_STORE / "lot_pca.json").exists() else set()


def ols(X, y):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    r = y - X @ b
    s2 = r @ r / (n - k)
    se = np.sqrt(np.diag(XtX_inv) * s2)
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (r @ r) / ss_tot
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    f = (r2 / (k - 1)) / ((1 - r2) / (n - k))
    return b, p, r2, adj, stats.f.sf(f, k - 1, n - k)


def metrics(pred, t):
    e = pred - t
    ae = np.abs(e)
    return {"median_abs_log_error": round(float(np.median(ae)), 4), "typical_miss_pct": round(float(np.expm1(np.median(ae))) * 100, 1),
            "rmse_log": round(float(np.sqrt((e ** 2).mean())), 4),
            "within_25pct": round(float((np.abs(np.expm1(e)) <= 0.25).mean()) * 100, 1),
            "r2_out_of_sample": round(float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()), 4)}


def main():
    workers = max(2, mp.cpu_count() - 1)
    A = FC.load()
    bbls, Zc, _, _ = T.cluster_matrix()
    pos = {b: n for n, b in enumerate(bbls)}
    labels, cen, order = T.segments(12, Zc)
    by_sale = np.array([labels[pos[r["primary_bbl"]]] if r["primary_bbl"] in pos else -1 for r in A["rows"]])
    qs = T.build_queries(A, by_sale, order, workers)
    cut = int(len(qs) * 0.8)
    train, test = qs[:cut], qs[cut:]

    # v1 on the test sales
    beta, mu, sd = T.fit_beta(train)
    p_v1 = []
    for q in test:
        s = -((q["Z"] - mu) / sd) @ beta
        o = np.argsort(-s, kind="stable")[:5]
        w = np.exp(s[o] - s[o].max())
        p_v1.append(float((w / w.sum() * q["y"][o]).sum()))
    p_v1 = np.array(p_v1)

    # factor matrix for every sale in the queries
    cols = LP.columns()
    vec = {r["bbl"]: r["vec"] for r in db.all("SELECT bbl, vec FROM lot_profiles")}
    names = list(cols) + ["sale_log_bsf", "sale_max_far", "sale_mih", "sale_lots_in_sale", "sale_vacant", "sale_log_front",
                          "sale_subway_km", "sale_log_ped", "sale_years_since_2000", "sale_log_nta_level", "sale_nta_level_missing"]

    def row(i):
        v = vec.get(A["bbl"][i])
        x = [float(a) for a in v] if v else [np.nan] * len(cols)
        for j, c in enumerate(cols):
            if c in PCA_LOG and not np.isnan(x[j]):
                x[j] = math.log1p(max(x[j], 0.0))
        lv = FC.G["levels"].get(int(A["day"][i])) or FC.nta_levels_for(A, int(A["day"][i]))
        lvl = lv.get(A["nta"][i])
        return x + [math.log(max(A["bsf"][i], 1)), A["far"][i], A["mih"][i], A["lots"][i], A["vacant"][i],
                    math.log(max(A["front"][i], 1)), A["subway"][i] / 1000, math.log1p(A["ped"][i]), A["day"][i] / 365.25,
                    math.log(lvl) if lvl else np.nan, 0.0 if lvl else 1.0]

    Xtr = np.array([row(q["i"]) for q in train])
    Xte = np.array([row(q["i"]) for q in test])
    ytr = np.array([q["t"] for q in train])
    yte = np.array([q["t"] for q in test])
    # fill missing with the training median (missing profile rows, missing neighborhood level)
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    # drop constant columns, then exact duplicates / collinear sets (pivoted QR keeps an independent subset)
    keep = np.where(Xtr.std(0) > 1e-9)[0]
    m, s = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
    Ztr = (Xtr[:, keep] - m) / s
    _, R, piv = linalg.qr(Ztr, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(R)) > 1e-6 * abs(R[0, 0])).sum())
    keep = keep[np.sort(piv[:rank])]
    n_all = len(keep)

    def design(X, idx):
        return np.column_stack([np.ones(len(X)), X[:, idx]])

    b, p, r2, adj, fp = ols(design(Xtr, keep), ytr)
    sig = keep[np.where(p[1:] < 0.05)[0]]
    full = {"factors": int(n_all), "train_r2": round(r2, 4), "train_adj_r2": round(adj, 4), "f_test_p": fp,
            "test": metrics(design(Xte, keep) @ b, yte)}

    b2, p2, r2b, adj2, fp2 = ols(design(Xtr, sig), ytr)
    p_one = design(Xte, sig) @ b2
    one = {"factors": int(len(sig)), "train_r2": round(r2b, 4), "train_adj_r2": round(adj2, 4), "f_test_p": fp2,
           "test": metrics(p_one, yte),
           "coefficients": sorted([{"factor": names[j], "coef_per_sd": round(float(c * Xtr[:, j].std()), 4), "p": float(pp)}
                                   for j, c, pp in zip(sig, b2[1:], p2[1:])], key=lambda d: -abs(d["coef_per_sd"]))}
    e1, e2 = np.abs(p_v1 - yte), np.abs(p_one - yte)
    out = {"train_sales": len(train), "test_sales": len(test),
           "v1_two_stage": {"test": metrics(p_v1, yte)},
           "one_stage_all_factors": full, "one_stage_significant": one,
           "one_stage_vs_v1": {"one_stage_closer_pct": round(float((e2 < e1).mean()) * 100, 1),
                               "wilcoxon_p_one_stage_better": float(stats.wilcoxon(e2, e1, alternative="less").pvalue),
                               "wilcoxon_p_v1_better": float(stats.wilcoxon(e1, e2, alternative="less").pvalue)}}
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
