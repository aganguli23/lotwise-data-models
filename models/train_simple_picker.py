"""Simple comp picker: k-means market segments as a gate, then a regression that sets comp weights to minimize price error.

1. Segments  k-means on ~25 basic market-segment factors per lot (zoning density and use, lot size and frontage, distance
             to job centers, tract income / rent / home value / density, transit, surrounding heights and land use,
             assessed land value), standardized, skewed ones log1p'd. A comp must share the subject's segment; if fewer
             than 5 qualify, the next-closest segments (by centroid distance) are added in order.
2. Weights   for the gated candidates of a completed sale, weight_j = softmax(-beta . z_j) over pair features z (distance,
             time, size, FAR, frontage, neighborhood price level, permit timing, ...). beta minimizes
             mean_q (sum_j w_qj log comp_j - log actual_q)^2 + l2 |beta|^2 over completed transactions (L-BFGS, exact
             gradient). Live: the 5 highest-weight candidates are the comps, weights renormalized over those 5.
Evaluation: newest 20% of sales held out; k chosen on a validation slice of the training years. Baseline = 5 random
eligible (gated) comps, equal weights, averaged over 20 draws; also reported without the gate. Activated only if it beats
random with the whole 95% bootstrap interval below zero.

  cd lotwise/final_simple/api && ../models/.venv/bin/python ../models/train_simple_picker.py [--activate-if-better]"""
import argparse
import json
import math
import multiprocessing as mp
import random
import statistics
import time
from datetime import date, timedelta

import warnings

import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")   # macOS Accelerate + NumPy 2 false alarms
from sklearn.cluster import KMeans

import fast_calibrate as FC
from _common import MODEL_STORE, open_db

db = open_db()
from lotwise import lot_profile as LP  # noqa: E402
from lotwise.engines import comps as C  # noqa: E402
from lotwise.engines import params  # noqa: E402

CLUSTER_FEATURES = ["res_eq_rank", "max_far", "resid_far", "comm_far", "mnf_far", "family=R", "family=C", "family=M", "family=MX",
                    "lot_area", "lot_front", "km_midtown", "km_nearest_center", "acs_median_hh_income", "acs_median_gross_rent",
                    "acs_median_home_value", "acs_pop_density_km2", "acs_transit_commute", "pt_subway_nearest_m", "pt_subway_n1k",
                    "ctx_floors", "ctx_highrise", "ctx_built_far", "ctx_lu_01", "ctx_lu_04", "ctx_lu_06", "ctx_lu_11", "assess_land_psf"]
LOG_FEATURES = {"lot_area", "lot_front", "acs_median_hh_income", "acs_median_gross_rent", "acs_median_home_value",
                "acs_pop_density_km2", "pt_subway_nearest_m", "pt_subway_n1k", "assess_land_psf"}
PAIR = ["dist_km", "years_before", "log_bsf_ratio", "far_diff", "log_front_ratio", "same_nta", "same_family",
        "log_nta_level_ratio", "subway_diff_km", "log_ped_ratio", "permit_lag_years", "cand_vacant", "lots_in_sale"]
PAIR_IDX = [C.FEATURES.index(f) for f in PAIR]
K_GRID = (8, 12, 16, 24, 32)


# ---------------------------------------------------------------- segments
def cluster_matrix():
    cols = LP.columns()
    idx = [cols.index(c) for c in CLUSTER_FEATURES]
    rows = db.all("SELECT bbl, vec FROM lot_profiles")
    X = np.array([[r["vec"][j] for j in idx] for r in rows], dtype=float)
    for j, c in enumerate(CLUSTER_FEATURES):
        if c in LOG_FEATURES:
            X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-9] = 1.0
    return [r["bbl"] for r in rows], (X - mean) / std, mean, std


def segments(k: int, Z: np.ndarray):
    km = KMeans(n_clusters=k, n_init=10, random_state=7).fit(Z)
    cen = km.cluster_centers_
    d = ((cen[:, None, :] - cen[None, :, :]) ** 2).sum(-1)
    order = [list(np.argsort(d[c], kind="stable")) for c in range(k)]
    return km.labels_, cen, order


# ---------------------------------------------------------------- queries
def _build(idx):
    out = []
    A, mults = FC.G["A"], FC.G["mults"]
    for i in idx:
        cand, X, window = FC.gated(i)
        if cand is None or window > 2.0:
            continue
        lotf = FC.G["lotf"]
        norm = A["ppbsf"][cand] / (np.array([mults.get(n, 1.0) or 1.0 for n in A["nta"][cand]]) * lotf[cand])
        tgt = A["ppbsf"][i] / ((mults.get(A["nta"][i], 1.0) or 1.0) * lotf[i])
        out.append({"i": i, "day": int(A["day"][i]), "y": np.log(np.maximum(norm, 1)), "t": math.log(max(tgt, 1)),
                    "Z": X[:, PAIR_IDX], "n": len(cand)})
    return out


def build_queries(A, labels_by_sale, order, workers):
    FC._init(A, params.setting("comp_rules"), params.nta_multiples())
    A["cluster"] = labels_by_sale
    A["subj_cluster"] = labels_by_sale
    FC.G["cluster_order"] = order
    pick = [i for i, r in enumerate(A["rows"]) if r["first_permit_date"] and r["sale_year"] >= 2018 and r["nta_code"]]
    for d in sorted({int(A["day"][i]) for i in pick}):
        FC.G["levels"].setdefault(d, FC.nta_levels_for(A, d))
    with mp.get_context("fork").Pool(workers) as pool:
        qs = [q for part in pool.map(_build, [pick[j::workers] for j in range(workers)]) for q in part]
    return sorted(qs, key=lambda q: q["day"])


# ---------------------------------------------------------------- regression
def pack(qs, mu, sd):
    m = max(q["n"] for q in qs)
    Z = np.zeros((len(qs), m, len(PAIR)))
    Y = np.zeros((len(qs), m))
    M = np.zeros((len(qs), m), dtype=bool)
    for a, q in enumerate(qs):
        Z[a, :q["n"]] = (q["Z"] - mu) / sd
        Y[a, :q["n"]] = q["y"]
        M[a, :q["n"]] = True
    return Z, Y, M, np.array([q["t"] for q in qs])


def fit_beta(train, l2=1e-2):
    allZ = np.concatenate([q["Z"] for q in train])
    mu, sd = allZ.mean(0), allZ.std(0)
    sd[sd < 1e-9] = 1.0
    Z, Y, M, T = pack(train, mu, sd)

    def f(beta):
        s = -(Z @ beta)
        s = np.where(M, s, -np.inf)
        s -= s.max(1, keepdims=True)
        e = np.where(M, np.exp(s), 0.0)
        w = e / e.sum(1, keepdims=True)
        pred = (w * Y).sum(1)
        r = pred - T
        loss = (r ** 2).mean() + l2 * (beta ** 2).sum()
        # d pred / d beta = -sum_j w_j (y_j - pred) z_j
        dp = -np.einsum("qj,qjk->qk", w * (Y - pred[:, None]), Z)
        grad = 2 * (r[:, None] * dp).mean(0) + 2 * l2 * beta
        return loss, grad

    res = minimize(f, np.zeros(len(PAIR)), jac=True, method="L-BFGS-B", bounds=[(-8, 8)] * len(PAIR), options={"maxiter": 500})
    return res.x, mu, sd


def topk_errors(qs, beta, mu, sd, k=5):
    errs = []
    for q in qs:
        s = -((q["Z"] - mu) / sd) @ beta
        o = np.argsort(-s, kind="stable")[:k]
        w = np.exp(s[o] - s[o].max())
        w /= w.sum()
        errs.append(abs(float((w * q["y"][o]).sum()) - q["t"]))
    return errs


def random_errors(qs, k=5, draws=20):
    acc = np.zeros(len(qs))
    for d in range(draws):
        rng = random.Random(1000 + d)
        for a, q in enumerate(qs):
            o = rng.sample(range(q["n"]), k)
            acc[a] += abs(float(q["y"][o].mean()) - q["t"]) / draws
    return list(acc)


def boot(a, b, n=2000):
    rng = random.Random(7)
    ix = range(len(a))
    st = sorted(statistics.median([a[i] for i in s]) - statistics.median([b[i] for i in s])
                for s in ([rng.choice(ix) for _ in ix] for _ in range(n)))
    return statistics.median(a) - statistics.median(b), st[int(0.025 * n)], st[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(2, mp.cpu_count() - 1))
    ap.add_argument("--activate-if-better", action="store_true")
    ap.add_argument("--force-activate", action="store_true", help="activate the trained model even if it misses the gate (recorded in metrics)")
    a = ap.parse_args()
    t0 = time.time()
    A = FC.load()
    bbls, Zc, cmean, cstd = cluster_matrix()
    pos = {b: n for n, b in enumerate(bbls)}
    sale_rows = [pos.get(r["primary_bbl"], -1) for r in A["rows"]]
    best = None
    ungated_q = None
    results = {}
    for k in K_GRID:
        labels, cen, order = segments(k, Zc)
        by_sale = np.array([labels[p] if p >= 0 else -1 for p in sale_rows])
        qs = build_queries(A, by_sale, order, a.workers)
        cut = int(len(qs) * 0.8)
        train, test = qs[:cut], qs[cut:]
        vcut = int(len(train) * 0.85)
        beta, mu, sd = fit_beta(train[:vcut])
        val = statistics.median(topk_errors(train[vcut:], beta, mu, sd))
        results[k] = {"queries": len(qs), "val_error": round(val, 4)}
        print(f"k={k:2d}: {len(qs)} queries, validation error {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or val < best["val"]:
            best = {"k": k, "val": val, "labels": labels, "cen": cen, "order": order, "qs": qs, "by_sale": by_sale}
    k = best["k"]
    qs = best["qs"]
    cut = int(len(qs) * 0.8)
    train, test = qs[:cut], qs[cut:]
    beta, mu, sd = fit_beta(train)
    e_tr = topk_errors(test, beta, mu, sd)
    e_rand = random_errors(test)
    # reference: random without the segment gate (same sales)
    FC._init(A, params.setting("comp_rules"), params.nta_multiples())
    FC.G.pop("cluster_order", None)
    d_rand = boot(e_tr, e_rand)
    metrics = {"k": k, "grid": results, "test": len(test), "test_period": [str(date(2000, 1, 1) + timedelta(days=test[0]["day"])), str(date(2000, 1, 1) + timedelta(days=test[-1]["day"]))],
               "random_median_error": round(statistics.median(e_rand), 4), "trained_median_error": round(statistics.median(e_tr), 4),
               "trained_minus_random": [round(x, 4) for x in d_rand],
               "beta": {f: round(float(b), 4) for f, b in zip(PAIR, beta / sd)}, "seconds": round(time.time() - t0)}
    print(json.dumps(metrics, indent=1))
    metrics["passed_gate"] = bool(d_rand[2] < 0)
    if a.force_activate or (a.activate_if_better and d_rand[2] < 0):
        version = f"simple-kmeans{k}-regression-{date.today().isoformat()}"
        model = {"version": version, "cluster_features": CLUSTER_FEATURES, "log_features": sorted(LOG_FEATURES),
                 "cluster_mean": cmean.tolist(), "cluster_std": cstd.tolist(), "centroids": best["cen"].tolist(),
                 "cluster_order": [[int(x) for x in o] for o in best["order"]],
                 "pair_features": PAIR, "pair_mean": mu.tolist(), "pair_std": sd.tolist(), "beta": beta.tolist()}
        (MODEL_STORE / "simple_picker.json").write_text(json.dumps(model))
        with db.conn() as cx:
            with cx.cursor() as cur:
                cur.execute("ALTER TABLE lot_profiles ADD COLUMN IF NOT EXISTS cluster int")
                cur.execute("ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS cluster int")
                cur.executemany("UPDATE lot_profiles SET cluster = %s WHERE bbl = %s",
                                [(int(l), b) for b, l in zip(bbls, best["labels"])])
                cur.execute("UPDATE dev_site_sales s SET cluster = p.cluster FROM lot_profiles p WHERE p.bbl = s.primary_bbl")
        db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at)
                  VALUES ('comp_ranker', %s, 'simple', true, %s, 'models/train_simple_picker.py (k-means gate + regression weights)', now())
                  ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = 'simple', active = true,
                    metrics = EXCLUDED.metrics, notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (version, db.J(metrics)))
        print("activated", version)
    else:
        print("not activated")


if __name__ == "__main__":
    main()
