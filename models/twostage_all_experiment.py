"""Experiment: two-stage comps picker on ALL factors vs one-stage comps picker on ALL factors (same sales, same Xs).

Two-stage (all):  Stage 1 k-means (k=12, as v1) on all 360 lot profile columns (skewed ones log1p, standardized).
                  Stage 2 v1's regression weights (softmax(-beta . z), fit to the site's price) on the 13 v1 Xs plus
                  |comp - site| on every lot profile column. Top 5 by weight set the value.
One-stage (all):  no gate. One OLS scores each comp's gap to the site's price on the same Xs. Top 5 smallest gap.
                  Reported with all Xs and with only the p < 0.05 Xs.
Both: same comp rules, same newest 20% test sales as v1. Training uses up to 40 random candidates per training sale
(memory). Test scores every candidate.

  cd lotwise/final_simple/api && LOTWISE_DATABASE_URL=postgresql:///lotwise_simple PYTHONPATH=../models \
      ../models/.venv/bin/python ../models/twostage_all_experiment.py out.json
"""
import json
import math
import multiprocessing as mp
import random
import sys

import numpy as np
from scipy import linalg, stats
from scipy.optimize import minimize
from sklearn.cluster import KMeans

import onestage_picker_experiment as OS
import train_simple_picker as T

FC, db, LP = T.FC, T.db, T.LP
CAP = 40


def _build_keep(idx):
    """train_simple_picker._build, but also keeps the candidate rows (needed for profile differences)."""
    out = []
    A, mults = FC.G["A"], FC.G["mults"]
    for i in idx:
        cand, X, window = FC.gated(i)
        if cand is None or window > 2.0:
            continue
        norm = A["ppbsf"][cand] / np.array([mults.get(n, 1.0) or 1.0 for n in A["nta"][cand]])
        tgt = A["ppbsf"][i] / (mults.get(A["nta"][i], 1.0) or 1.0)
        out.append({"i": i, "day": int(A["day"][i]), "y": np.log(np.maximum(norm, 1)), "t": math.log(max(tgt, 1)),
                    "Z": X[:, T.PAIR_IDX], "n": len(cand), "cand": cand})
    return out


def fit_softmax(Zs, Ys, T_, l2=1e-2):
    """v1's Stage 2 fit for any number of Xs. Zs: list of (n_j, d) standardized arrays."""
    d = Zs[0].shape[1]
    m = max(len(z) for z in Zs)
    Z = np.zeros((len(Zs), m, d), dtype=np.float32)
    Y = np.zeros((len(Zs), m))
    M = np.zeros((len(Zs), m), dtype=bool)
    for a, (z, y) in enumerate(zip(Zs, Ys)):
        Z[a, :len(z)], Y[a, :len(z)], M[a, :len(z)] = z, y, True

    def f(beta):
        s = np.where(M, -(Z @ beta.astype(np.float32)).astype(float), -np.inf)
        s -= s.max(1, keepdims=True)
        e = np.where(M, np.exp(s), 0.0)
        w = e / e.sum(1, keepdims=True)
        pred = (w * Y).sum(1)
        r = pred - T_
        dp = -np.einsum("qj,qjk->qk", (w * (Y - pred[:, None])).astype(np.float32), Z).astype(float)
        return (r ** 2).mean() + l2 * (beta ** 2).sum(), 2 * (r[:, None] * dp).mean(0) + 2 * l2 * beta

    return minimize(f, np.zeros(d), jac=True, method="L-BFGS-B", bounds=[(-8, 8)] * d, options={"maxiter": 500}).x


def main():
    workers = max(2, mp.cpu_count() - 1)
    A = FC.load()
    cols = LP.columns()
    logc = OS.PCA_LOG

    # ---- Stage 1 on all 360 columns
    rows = db.all("SELECT bbl, vec FROM lot_profiles")
    L = np.array([r["vec"] for r in rows], dtype=float)
    for j, c in enumerate(cols):
        if c in logc:
            L[:, j] = np.log1p(np.clip(L[:, j], 0, None))
    sd = L.std(0)
    Lz = (L[:, sd > 1e-9] - L[:, sd > 1e-9].mean(0)) / sd[sd > 1e-9]
    km = KMeans(n_clusters=12, n_init=10, random_state=7).fit(Lz)
    cen = km.cluster_centers_
    order = [list(np.argsort(((cen - cen[c]) ** 2).sum(1), kind="stable")) for c in range(12)]
    pos = {r["bbl"]: n for n, r in enumerate(rows)}
    by_sale = np.array([km.labels_[pos[r["primary_bbl"]]] if r["primary_bbl"] in pos else -1 for r in A["rows"]])
    T._build = _build_keep
    qs = T.build_queries(A, by_sale, order, workers)
    cut = int(len(qs) * 0.8)
    train, test = qs[:cut], qs[cut:]
    t_of = {q["i"]: q["t"] for q in qs}
    yte = np.array([q["t"] for q in test])

    # ---- lot profile per sale row (log1p, missing = median)
    vec = {r["bbl"]: r["vec"] for r in rows}
    P = np.array([vec.get(b) or [np.nan] * len(cols) for b in A["bbl"]], dtype=float)
    for j, c in enumerate(cols):
        if c in logc:
            P[:, j] = np.log1p(np.clip(P[:, j], 0, None))
    med = np.nanmedian(P, axis=0)
    P = np.where(np.isnan(P), np.where(np.isnan(med), 0, med), P)
    names = T.PAIR + [f"diff:{c}" for c in cols]

    def X_of(i, cand, Zp):
        return np.hstack([Zp, np.abs(P[cand] - P[i])])

    # ---- one shared X set: drop constant and collinear columns on training pairs
    rng = np.random.default_rng(7)
    samp = []
    for q in train:
        sel = rng.choice(q["n"], size=min(CAP, q["n"]), replace=False)
        samp.append((q, sel))
    Xs = np.vstack([X_of(q["i"], q["cand"][s], q["Z"][s]) for q, s in samp])
    keep = np.where(Xs.std(0) > 1e-9)[0]
    sub = rng.choice(len(Xs), size=min(60000, len(Xs)), replace=False)
    mu0, sd0 = Xs[:, keep].mean(0), Xs[:, keep].std(0)
    _, R, piv = linalg.qr((Xs[sub][:, keep] - mu0) / sd0, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(R)) > 1e-6 * abs(R[0, 0])).sum())
    keep = keep[np.sort(piv[:rank])]
    mu, sdv = Xs[:, keep].mean(0), Xs[:, keep].std(0)
    del Xs

    # ---- two-stage (all): fit the softmax weights, pick on the test sales
    Zs = [((X_of(q["i"], q["cand"][s], q["Z"][s])[:, keep] - mu) / sdv).astype(np.float32) for q, s in samp]
    beta = fit_softmax(Zs, [q["y"][s] for q, s in samp], np.array([q["t"] for q, _ in samp]))
    del Zs
    two = []
    for q in test:
        s = -((X_of(q["i"], q["cand"], q["Z"])[:, keep] - mu) / sdv) @ beta
        o = np.argsort(-s, kind="stable")[:5]
        w = np.exp(s[o] - s[o].max())
        two.append(float((w / w.sum() * q["y"][o]).sum()))
    two = np.array(two)

    # ---- v1 (28 + 13) for reference, on the same test sales
    T._build = _build_keep
    bbls, Zc, _, _ = T.cluster_matrix()
    p1 = {b: n for n, b in enumerate(bbls)}
    lab1, _, ord1 = T.segments(12, Zc)
    qs1 = T.build_queries(A, np.array([lab1[p1[r["primary_bbl"]]] if r["primary_bbl"] in p1 else -1 for r in A["rows"]]), ord1, workers)
    c1 = int(len(qs1) * 0.8)
    b1, m1, s1 = T.fit_beta(qs1[:c1])
    v1_by = {}
    for q in qs1[c1:]:
        s = -((q["Z"] - m1) / s1) @ b1
        o = np.argsort(-s, kind="stable")[:5]
        w = np.exp(s[o] - s[o].max())
        v1_by[q["i"]] = float((w / w.sum() * q["y"][o]).sum())

    # ---- one-stage (all): ungated candidates, OLS on the gap, same Xs
    FC._init(A, T.params.setting("comp_rules"), T.params.nta_multiples())
    FC.G.pop("cluster_order", None)
    ids = [q["i"] for q in qs]
    for d in sorted({int(A["day"][i]) for i in ids}):
        FC.G["levels"].setdefault(d, FC.nta_levels_for(A, d))
    with mp.get_context("fork").Pool(workers) as pool:
        got = {g[0]: g for part in pool.map(OS._cands, [ids[j::workers] for j in range(workers)]) for g in part}
    Xo, yo = [], []
    for q in train:
        g = got.get(q["i"])
        if g is None:
            continue
        i, cand, ylog, Zp = g
        sel = rng.choice(len(cand), size=min(CAP, len(cand)), replace=False)
        Xo.append(X_of(i, cand[sel], Zp[sel])[:, keep])
        yo.append(np.abs(ylog[sel] - t_of[i]))
    Xo, yo = np.vstack(Xo), np.concatenate(yo)
    D = lambda X: np.column_stack([np.ones(len(X)), X])  # noqa: E731
    b_all, p_all, r2a, adja, fpa = OS.ols(D(Xo), yo)
    sig = np.where(p_all[1:] < 0.05)[0]
    b_sig, _, r2s, adjs, fps = OS.ols(D(Xo[:, sig]), yo)

    def one_pick(coef, idx):
        out = []
        for q in test:
            g = got.get(q["i"])
            if g is None:
                out.append(np.nan)
                continue
            i, cand, ylog, Zp = g
            gap = D(X_of(i, cand, Zp)[:, keep][:, idx]) @ coef
            out.append(float(ylog[np.argsort(gap, kind="stable")[:5]].mean()))
        return np.array(out)

    one_all = one_pick(b_all, np.arange(len(keep)))
    one_sig = one_pick(b_sig, sig)
    v1 = np.array([v1_by.get(q["i"], np.nan) for q in test])
    rand = np.array([np.mean([q["y"][random.Random(1000 + d).sample(range(q["n"]), 5)].mean() for d in range(20)]) for q in test])
    ok = ~np.isnan(one_all) & ~np.isnan(v1)

    def wil(a, c):
        ea, ec = np.abs(a[ok] - yte[ok]), np.abs(c[ok] - yte[ok])
        return {"closer_pct": round(float((ea < ec).mean()) * 100, 1),
                "p_first_better": float(stats.wilcoxon(ea, ec, alternative="less").pvalue),
                "p_second_better": float(stats.wilcoxon(ec, ea, alternative="less").pvalue)}

    res = {"train_sales": len(train), "test_sales": int(ok.sum()), "xs_after_dedup": int(len(keep)),
           "test": {"random_5_gated_all": OS.metrics(rand[ok], yte[ok]), "v1_two_stage_28_13": OS.metrics(v1[ok], yte[ok]),
                    "two_stage_all": OS.metrics(two[ok], yte[ok]), "one_stage_all": OS.metrics(one_all[ok], yte[ok]),
                    "one_stage_significant": OS.metrics(one_sig[ok], yte[ok])},
           "one_stage_ols": {"all": {"xs": int(len(keep)), "pair_r2": round(r2a, 4), "f_test_p": fpa},
                             "significant": {"xs": int(len(sig)), "pair_r2": round(r2s, 4), "f_test_p": fps}},
           "two_stage_all_vs_one_stage_all": wil(two, one_all),
           "two_stage_all_vs_one_stage_significant": wil(two, one_sig),
           "two_stage_all_vs_v1": wil(two, v1), "two_stage_all_vs_random": wil(two, rand),
           "one_stage_all_vs_v1": wil(one_all, v1),
           "two_stage_top_betas": sorted([{"x": names[j], "beta_per_sd": round(float(b), 3)} for j, b in zip(keep, beta)],
                                         key=lambda d: -abs(d["beta_per_sd"]))[:15]}
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
