"""Experiment: a one-stage comps picker (one regression scores every comp) vs the two-stage v1 (k-means gate + regression weights).

Same train and test sales as v1 (newest 20% held out), same comp rules (2 year window, frontage), no k-means gate.
1. Rows: one per (site, candidate comp) pair. Y = how far off the comp is: |log comp normalized $/BSF - log site normalized $/BSF|.
2. Xs: the 13 v1 comp vs site Xs plus |comp - site| on every lot profile column (skewed ones log1p first).
3. OLS on all Xs (training pairs, up to 40 random candidates per sale), keep p < 0.05, refit on those (the one-stage model).
4. Pick: score every candidate of a test sale, take the 5 with the smallest predicted gap, value = their average.
Scored exactly like v1: error of that value against the site's actual normalized log $/BSF.

  cd lotwise/final_simple/api && LOTWISE_DATABASE_URL=postgresql:///lotwise_simple PYTHONPATH=../models \
      ../models/.venv/bin/python ../models/onestage_picker_experiment.py out.json
"""
import json
import math
import multiprocessing as mp
import random
import sys

import numpy as np
from scipy import linalg, stats

import train_simple_picker as T

FC, db, LP = T.FC, T.db, T.LP
PCA_JSON = T.MODEL_STORE / "lot_pca.json"
PCA_LOG = set(json.load(open(PCA_JSON))["log_columns"]) if PCA_JSON.exists() else set()
P = None   # lot profile matrix per sale row, set before fork


def _cands(idx):
    out = []
    A, mults = FC.G["A"], FC.G["mults"]
    for i in idx:
        cand, X, window = FC.gated(i)
        if cand is None or window > 2.0:
            continue
        norm = A["ppbsf"][cand] / np.array([mults.get(n, 1.0) or 1.0 for n in A["nta"][cand]])
        out.append((i, cand, np.log(np.maximum(norm, 1)), X[:, T.PAIR_IDX]))
    return out


def ols(X, y):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    r = y - X @ b
    s2 = r @ r / (n - k)
    se = np.sqrt(np.diag(XtX_inv) * s2)
    p = 2 * stats.t.sf(np.abs(b / se), n - k)
    r2 = 1 - (r @ r) / ((y - y.mean()) ** 2).sum()
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    fp = stats.f.sf((r2 / (k - 1)) / ((1 - r2) / (n - k)), k - 1, n - k)
    return b, p, float(r2), float(adj), float(fp)


def metrics(pred, t):
    e = pred - t
    ae = np.abs(e)
    return {"median_abs_log_error": round(float(np.median(ae)), 4), "typical_miss_pct": round(float(np.expm1(np.median(ae))) * 100, 1),
            "rmse_log": round(float(np.sqrt((e ** 2).mean())), 4),
            "within_25pct": round(float((np.abs(np.expm1(e)) <= 0.25).mean()) * 100, 1),
            "r2_of_value_vs_actual": round(float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()), 4)}


def main():
    global P
    workers = max(2, mp.cpu_count() - 1)
    A = FC.load()
    bbls, Zc, _, _ = T.cluster_matrix()
    pos = {b: n for n, b in enumerate(bbls)}
    labels, cen, order = T.segments(12, Zc)
    by_sale = np.array([labels[pos[r["primary_bbl"]]] if r["primary_bbl"] in pos else -1 for r in A["rows"]])
    qs = T.build_queries(A, by_sale, order, workers)
    cut = int(len(qs) * 0.8)
    train, test = qs[:cut], qs[cut:]
    t_of = {q["i"]: q["t"] for q in qs}

    # ---- v1 (two-stage) and random-gated on the test sales
    beta, mu, sd = T.fit_beta(train)
    v1 = []
    for q in test:
        s = -((q["Z"] - mu) / sd) @ beta
        o = np.argsort(-s, kind="stable")[:5]
        w = np.exp(s[o] - s[o].max())
        v1.append(float((w / w.sum() * q["y"][o]).sum()))
    v1 = np.array(v1)
    yte = np.array([q["t"] for q in test])
    rand_gated = np.array([np.mean([q["y"][random.Random(1000 + d).sample(range(q["n"]), 5)].mean() for d in range(20)]) for q in test])

    # ---- lot profile matrix per sale (log1p skewed, missing = column median)
    cols = LP.columns()
    vec = {r["bbl"]: r["vec"] for r in db.all("SELECT bbl, vec FROM lot_profiles")}
    P = np.array([vec.get(b) or [np.nan] * len(cols) for b in A["bbl"]], dtype=float)
    for j, c in enumerate(cols):
        if c in PCA_LOG:
            P[:, j] = np.log1p(np.clip(P[:, j], 0, None))
    med = np.nanmedian(P, axis=0)
    P = np.where(np.isnan(P), np.where(np.isnan(med), 0, med), P)

    # ---- ungated candidates for the same sales (same comp rules, no k-means gate)
    FC._init(A, T.params.setting("comp_rules"), T.params.nta_multiples())
    FC.G.pop("cluster_order", None)
    for d in sorted({int(A["day"][q["i"]]) for q in qs}):
        FC.G["levels"].setdefault(d, FC.nta_levels_for(A, d))
    ids = [q["i"] for q in qs]
    with mp.get_context("fork").Pool(workers) as pool:
        got = {g[0]: g for part in pool.map(_cands, [ids[j::workers] for j in range(workers)]) for g in part}
    names = T.PAIR + [f"diff:{c}" for c in cols]

    pair_only = "--pair-only" in sys.argv   # just the 13 v1 Xs, no lot profile differences
    if pair_only:
        names = list(T.PAIR)

    def pair_X(i, cand, Zp):
        if pair_only:
            return Zp.astype(np.float32)
        return np.hstack([Zp, np.abs(P[cand] - P[i])]).astype(np.float32)

    rng = np.random.default_rng(7)
    Xs, ys = [], []
    for q in train:
        g = got.get(q["i"])
        if g is None:
            continue
        i, cand, ylog, Zp = g
        sel = rng.choice(len(cand), size=min(40, len(cand)), replace=False)
        Xs.append(pair_X(i, cand[sel], Zp[sel]))
        ys.append(np.abs(ylog[sel] - t_of[i]))
    Xtr, ytr = np.vstack(Xs).astype(float), np.concatenate(ys)
    keep = np.where(Xtr.std(0) > 1e-9)[0]
    m_, s_ = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
    sub = rng.choice(len(Xtr), size=min(60000, len(Xtr)), replace=False)
    _, R, piv = linalg.qr((Xtr[sub][:, keep] - m_) / s_, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(R)) > 1e-6 * abs(R[0, 0])).sum())
    keep = keep[np.sort(piv[:rank])]

    def design(X, idx):
        return np.column_stack([np.ones(len(X)), X[:, idx]])

    b_all, p_all, r2a, adja, fpa = ols(design(Xtr, keep), ytr)
    sig = keep[np.where(p_all[1:] < 0.05)[0]]
    b, p, r2, adj, fp = ols(design(Xtr, sig), ytr)

    # ---- pick on the test sales
    def pick(coef, idx):
        out = []
        for q in test:
            g = got.get(q["i"])
            if g is None:
                out.append(np.nan)
                continue
            i, cand, ylog, Zp = g
            X = pair_X(i, cand, Zp).astype(float)
            gap = design(X, idx) @ coef
            o = np.argsort(gap, kind="stable")[:5]
            out.append(float(ylog[o].mean()))
        return np.array(out)

    one_all, one_sig = pick(b_all, keep), pick(b, sig)
    ok = ~np.isnan(one_sig)
    rand_ungated = []
    for q in test:
        g = got.get(q["i"])
        rand_ungated.append(np.nan if g is None else
                            np.mean([g[2][random.Random(1000 + d).sample(range(len(g[1])), 5)].mean() for d in range(20)]))
    rand_ungated = np.array(rand_ungated)

    def wil(a, c):   # one-sided: a's errors smaller than c's
        ea, ec = np.abs(a[ok] - yte[ok]), np.abs(c[ok] - yte[ok])
        return {"closer_pct": round(float((ea < ec).mean()) * 100, 1), "p_better": float(stats.wilcoxon(ea, ec, alternative="less").pvalue),
                "p_worse": float(stats.wilcoxon(ec, ea, alternative="less").pvalue)}

    res = {"train_sales": len(train), "test_sales": int(ok.sum()), "train_pairs": len(ytr),
           "test": {"v1_two_stage": metrics(v1[ok], yte[ok]), "one_stage_significant": metrics(one_sig[ok], yte[ok]),
                    "one_stage_all_factors": metrics(one_all[ok], yte[ok]),
                    "random_5_gated": metrics(rand_gated[ok], yte[ok]), "random_5_ungated": metrics(rand_ungated[ok], yte[ok])},
           "scoring_regression": {"all_factors": {"factors": int(len(keep)), "pair_r2": round(r2a, 4), "adj_r2": round(adja, 4), "f_test_p": fpa},
                                  "significant": {"factors": int(len(sig)), "pair_r2": round(r2, 4), "adj_r2": round(adj, 4), "f_test_p": fp}},
           "one_stage_vs_v1": wil(one_sig, v1), "one_stage_vs_random_ungated": wil(one_sig, rand_ungated),
           "v1_vs_random_gated": wil(v1, rand_gated),
           "significant_factors": sorted([{"x": names[j], "coef_per_sd": round(float(c * Xtr[:, j].std()), 4), "p": float(pp)}
                                          for j, c, pp in zip(sig, b[1:], p[1:])], key=lambda d: -abs(d["coef_per_sd"]))}
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
