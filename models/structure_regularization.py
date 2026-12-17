"""Regularization of the air rights / ground lease multiples, chosen by repeated 10-fold cross-validation on the real deals (2026-12-14).

Tuned: the BYM2 priors (beta_sd ridge on the lot features, pc_sigma_u on the NTA effect, b0_sd on the overall shift), how many deals
the model estimate counts as against the nearby ones (anchor_k), and a smooth limit on the final price as a share of land value:
  share = default x exp(B x tanh(log(share / default) / B))      (B = inf: no limit)
so ordinary results barely move and none can pass default x e^B. Air rights are then capped at 75% of land $/BSF (user rule). Folds and prior settings run in parallel, the rest is array math.
  cd lotwise/final/api && PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../models/.venv/bin/python ../models/structure_regularization.py"""
import itertools
import math
import multiprocessing as mp

import numpy as np

from lotwise import bym2, calibrate_v2 as K, db
from lotwise.engines import devsite, lotmult, params

GRID = list(itertools.product((.02, .05, .1), (.1, .25), (.05, .15, .3)))     # beta_sd, pc_sigma_u, b0_sd
ANCHOR = {"air_rights": (.25, .5, 1, 1.5, 2, 3, 5), "ground_lease": (1, 2, 3, 5, 8, 12)}
BOUND = (math.log(1.5), math.log(1.75), math.log(2), math.log(2.5), math.log(3), math.inf)
CAP = {"air_rights": math.log(.75 / .50), "ground_lease": math.log(1 / .60)}       # hard cap on the share (log, against the default)
ZCLIP, REPS, FOLDS = 2.5, 3, 10
S = {}


def soft(x, b):
    return x if math.isinf(b) else b * np.tanh(x / b)


def prep(s):
    rows = db.all("""SELECT * FROM structure_comps WHERE structure = %s AND NOT is_synthetic AND verified AND fit_weight > 0
                       AND implied_multiple > 0 AND coalesce(detail->>'base_quality', 'ok') = 'ok' ORDER BY id""", (s,))
    codes = sorted(r["nta_code"] for r in db.all("SELECT nta_code FROM nta_2020 WHERE nta_code LIKE 'MN%%' OR nta_code LIKE 'BK%%'"))
    ix = {c: i for i, c in enumerate(codes)}
    rows = [r for r in rows if r["nta_code"] in ix]
    edges = [(ix[r["nta_code"]], ix[r["neighbor"]]) for r in db.all("SELECT nta_code, neighbor FROM nta_adjacency") if r["nta_code"] in ix and r["neighbor"] in ix]
    X = np.array([[np.nan if v is None else float(v) for v in K.structure_lot_x(r)] for r in rows])
    near = []
    for r in rows:
        nb = devsite.structure_comps_near(K.subject_from_comp(r), s, str(r["deal_date"]), exclude_ids=[r["id"]], exclude_bbls=[r["bbl"]])
        base = float(r["engine_base_ppbsf"]); w = np.array([float(x["fit_weight"]) for x in nb])
        l = np.array([math.log(float(x["comp_metric_value"]) / float(x["comp_metric_sf"]) / base / params.PRIORS[s]) for x in nb])
        near.append((w.sum(), float(w @ l) if len(w) else 0.0))
    S[s] = {"X": X, "y": np.array([math.log(float(r["implied_multiple"]) / params.PRIORS[s]) for r in rows]), "w": np.array([float(r["fit_weight"]) for r in rows]),
            "a": np.array([ix[r["nta_code"]] for r in rows]), "K": len(codes), "e": edges, "near": np.array(near), "boro": np.array([str(r["bbl"])[0] for r in rows])}


def fold(job):
    s, (bs, pc, b0), te = job
    d = S[s]; tr = np.setdiff1d(np.arange(len(d["y"])), te)
    mean = np.nan_to_num(np.nanmean(d["X"][tr], 0)); sd = np.nanstd(d["X"][tr], 0); sd[~(sd > 0)] = 1
    Z = np.clip(np.where(np.isnan(d["X"]), 0, (d["X"] - mean) / sd), -ZCLIP, ZCLIP)
    f = bym2.fit(np.clip(d["y"][tr], -1, 1), Z[tr], d["a"][tr], d["K"], d["e"], beta_sd=bs, b0_sd=b0, pc_sigma_u=pc, w=d["w"][tr])
    return np.array(f["area_log"])[d["a"][te]] + Z[te] @ np.array(f["beta"])


def main():
    db.pool.open()
    for s in ANCHOR:
        prep(s)
    db.pool.close()
    jobs, meta = [], []
    for s in ANCHOR:
        n = len(S[s]["y"])
        for rep in range(REPS):
            for k, te in enumerate(np.array_split(np.random.default_rng(rep).permutation(n), FOLDS)):
                for g in GRID:
                    jobs.append((s, g, np.sort(te))); meta.append((s, g, rep))
    with mp.get_context("fork").Pool(8) as p:
        res = p.map(fold, jobs, chunksize=4)
    for s in ANCHOR:
        d = S[s]; P = {}
        for (ss, g, rep), (_, _, te), m in zip(meta, jobs, res):
            if ss == s:
                P.setdefault(g, np.zeros((REPS, len(d["y"]))))[rep, te] = m
        out = []
        for g, m in P.items():
            for k in ANCHOR[s]:
                for b in BOUND:
                    lm = np.minimum(soft(m, b), CAP[s])                                   # the multiple is limited, then its blend with nearby deals
                    has = d["near"][:, 0] > 0
                    z = np.where(has, soft((d["near"][:, 1] + k * lm) / (d["near"][:, 0] + k), b), lm)
                    z = np.minimum(z, CAP[s])
                    e = np.abs(z - d["y"])
                    out.append((np.mean(e), np.mean(np.median(e, 1)), np.mean(np.quantile(e, .9, 1)), np.mean(np.expm1(e) <= .25), math.exp(z.max()) * params.PRIORS[s], g, k, b))
        out.sort(key=lambda r: r[0])
        show = lambda t, r: print(f"  {t:22s} mean {r[0]:.4f} median {r[1]:.3f} p90 {r[2]:.3f} in25 {r[3]:.2f} highest share {r[4]:.3f} | beta_sd, pc, b0_sd {r[5]} anchor_k {r[6]} limit x{math.exp(r[7]):.2f}")  # noqa: E731
        print(f"{s}: {len(d['y'])} deals, {(d['near'][:, 0] > 0).sum()} with a nearby deal, default only: mean {np.abs(d['y']).mean():.4f} median {np.median(np.abs(d['y'])):.3f}; by borough", {b: int((d['boro'] == b).sum()) for b in "13"})
        cur = [r for r in out if r[5] == (.1, .25, .15) and r[6] == (.25 if s == "air_rights" else 2) and math.isinf(r[7])][0]
        show("now", cur)
        for r in out[:6]:
            show("best", r)
        for b in BOUND:
            show(f"best at limit x{math.exp(b):.2f}", next(r for r in out if r[7] == b))


if __name__ == "__main__":
    main()
