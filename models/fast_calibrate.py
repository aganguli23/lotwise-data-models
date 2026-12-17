"""Fast fee calibration: the same reverse valuations as lotwise.calibrate_v2.calibrate_fee, vectorized and parallel.

Identical rules to the live engine (engines/comps.candidates + engines/devsite.pick_comps/base_ppbsf):
  candidates  sold before the date and within the window, NB/DM permit filed before the date, frontage band, not a 3 SD
              outlier, own lot excluded, smallest box (0.015 ... 0.6 deg) holding >= min_candidates rows;
              frontage band widens 0 -> 1 -> 2, then the window widens to 3 and 5 years, until >= 5 candidates
  features    engines/comps.features (incl. NTA price level as of the date and the lot-profile PCA differences)
  scores      the live comp picker: the exported CatBoost model evaluated as arrays (oblivious trees, same bit math), or
              the hand-weighted baseline when no trained model is active
  base        top 5, softmax(score / 0.6) weights, geometric mean of NTA-normalized $/BSF
Every run first checks a sample of sales against the slow path (engines.devsite.fee_ppbsf) and stops if any differs.

  cd lotwise/final/api && ../models/.venv/bin/python ../models/fast_calibrate.py [--check 40] [--workers 8]
Then the structure steps (fast already): python -m lotwise.calibrate_v2 --skip-fee   (see calibrate_v2.run_all)"""
import argparse
import importlib
import json
import math
import multiprocessing as mp
import random
import statistics
import time
from datetime import date, timedelta

import numpy as np

from _common import open_db

db = open_db()
from lotwise import calibrate_v2 as K  # noqa: E402
from lotwise.engines import lotmult  # noqa: E402
from lotwise.calibration import subject_from_sale  # noqa: E402
from lotwise.engines import comps as C  # noqa: E402
from lotwise.engines import devsite, params  # noqa: E402
from lotwise.engines.ranker import BASELINE_WEIGHTS, get_ranker  # noqa: E402

BOXES, WIDE_BOXES = C.BOXES, C.WIDE_BOXES
G = {}          # arrays shared with worker processes (fork)


# ---------------------------------------------------------------- data
def load():
    rows = db.all("""SELECT s.sale_id, s.sale_date, s.nta_code, s.primary_bbl, s.zonedist1, s.zoning_family, s.price_per_bsf, s.bsf,
                            s.max_far, s.mih, s.lots_in_sale, s.lotfront, s.first_permit_date, s.bldgclass_at_sale, s.subway_dist_m,
                            s.lat, s.lon, s.sale_year, s.usable_for_model, s.ppbsf_outlier, s.borough_name, s.sale_price,
                            s.dob_nb_filings, f.ped_count
                     FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)""")
    pcs = {r["bbl"]: np.array(r["pcs"], dtype=float) for r in db.all("SELECT bbl, pcs FROM lot_profiles WHERE pcs IS NOT NULL")}
    elig = [r for r in rows if r["usable_for_model"] and not r["ppbsf_outlier"] and r["lat"] is not None]
    n = len(elig)
    f = lambda k, d=0.0: np.array([float(r[k]) if r[k] is not None else d for r in elig])  # noqa: E731
    day = lambda d: (d - date(2000, 1, 1)).days  # noqa: E731
    A = {
        "sale_id": np.array([r["sale_id"] for r in elig]), "bbl": np.array([r["primary_bbl"] or "" for r in elig]),
        "nta": np.array([r["nta_code"] or "" for r in elig]), "lat": f("lat"), "lon": f("lon"),
        "day": np.array([day(r["sale_date"]) for r in elig]),
        "permit_day": np.array([day(r["first_permit_date"]) if r["first_permit_date"] else 10 ** 9 for r in elig]),
        "front": f("lotfront", 0.0), "ppbsf": f("price_per_bsf"), "bsf": f("bsf", 1.0), "far": f("max_far"),
        "mih": np.array([1.0 if r["mih"] == "Y" else 0.0 for r in elig]), "lots": f("lots_in_sale", 1.0),
        "subway": f("subway_dist_m"), "ped": f("ped_count", 0.0),
        "vacant": np.array([1.0 if str(r["bldgclass_at_sale"] or "").startswith("V") else 0.0 for r in elig]),
        "family": np.array([r["zoning_family"] or C.zoning_family(r["zonedist1"]) for r in elig]),
        "pcs": np.stack([pcs.get(r["primary_bbl"], np.full(len(next(iter(pcs.values()))), np.nan)) for r in elig]),
        "boro": np.array([r["borough_name"] or "" for r in elig]),
        "rows": elig,
    }
    A["has_pcs"] = ~np.isnan(A["pcs"][:, 0])
    return A


def nta_levels_for(A, as_of_day: int) -> dict:
    """engines.comps.nta_levels: median $/BSF per NTA over the 24 months before the date, NTAs with >= 3 sales."""
    lo = date(2000, 1, 1) + timedelta(days=as_of_day)
    start = (lo.replace(day=1) if False else lo)
    # SQL uses sale_date >= as_of - interval '24 months' (calendar months)
    y, m = start.year, start.month - 24
    while m <= 0:
        m += 12
        y -= 1
    import calendar
    d0 = date(y, m, min(start.day, calendar.monthrange(y, m)[1]))
    mask = (A["day"] < as_of_day) & (A["day"] >= (d0 - date(2000, 1, 1)).days) & (A["nta"] != "")
    out = {}
    for nta in np.unique(A["nta"][mask]):
        v = A["ppbsf"][mask & (A["nta"] == nta)]
        if len(v) >= 3:
            out[nta] = float(np.median(v))
    return out


def months_back(as_of_day: int, months: int) -> int:
    import calendar
    d = date(2000, 1, 1) + timedelta(days=as_of_day)
    y, m = d.year, d.month - months
    while m <= 0:
        m += 12
        y -= 1
    return (date(y, m, min(d.day, calendar.monthrange(y, m)[1])) - date(2000, 1, 1)).days


# ---------------------------------------------------------------- picker as arrays
class FastTrees:
    """Vectorized evaluation of the exported CatBoost model (model_store/comp_ranker.py), same math as apply_catboost_model."""

    def __init__(self, module):
        m = module.catboost_model
        self.idx = list(m.float_features_index)
        self.borders = [np.array(b, dtype=float) for b in m.float_feature_borders]
        self.depth = np.array(m.tree_depth)
        self.split_border = np.array(m.tree_split_border)
        self.split_feat = np.array(m.tree_split_feature_index)
        self.xor = np.array(m.tree_split_xor_mask)
        self.leaves = np.array([v[0] if isinstance(v, (list, tuple)) else v for v in m.leaf_values], dtype=float)
        self.scale, self.bias = float(m.scale), float(m.biases[0])

    def __call__(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        bins = []
        for i, b in enumerate(self.borders):
            if len(b):
                bins.append((X[:, self.idx[i]][:, None] > b[None, :]).sum(1))
        Bm = np.stack(bins, 1) if bins else np.zeros((n, 0))
        out = np.zeros(n)
        si, li = 0, 0
        for d in self.depth:
            index = np.zeros(n, dtype=np.int64)
            for k in range(d):
                index |= (((Bm[:, self.split_feat[si + k]] ^ self.xor[si + k]) >= self.split_border[si + k]).astype(np.int64) << k)
            out += self.leaves[li + index]
            si += d
            li += 1 << d
        return self.scale * out + self.bias


OVERRIDE = {}   # {"scorer": fn(X) -> scores}: the evaluation scores other pickers (hand-weighted, random) through this


def make_scorer():
    if OVERRIDE.get("scorer"):
        return OVERRIDE["scorer"], OVERRIDE.get("version", "override")
    r = get_ranker()
    w = np.array([BASELINE_WEIGHTS.get(k, 0.0) for k in C.FEATURES])
    if r.kind == "trained":
        return FastTrees(importlib.import_module("lotwise.model_store.comp_ranker")), r.version
    if r.kind == "corrected":
        trees = FastTrees(importlib.import_module("lotwise.model_store.comp_ranker"))
        return (lambda X: X @ w + trees(X)), r.version
    return (lambda X: X @ w), r.version


# ---------------------------------------------------------------- one reverse valuation
def fee_base(i: int) -> tuple[float, int, bool] | None:
    A, cfg, scorer, mults = G["A"], G["cfg"], G["scorer"], G["mults"]
    r = A["rows"][i]
    as_of = int(A["day"][i])
    lat, lon = A["lat"][i], A["lon"][i]
    sf = A["front"][i]
    base_mask = (A["bbl"] != A["bbl"][i]) & (A["permit_day"] < as_of) & (A["day"] < as_of) & (A["boro"] == A["boro"][i])
    plan = [(float(cfg["window_years"]), w, False) for w in (0, 1, 2)] + [(float(y), 2, False) for y in cfg["fallback_years"]]
    plan.append((float(cfg["fallback_years"][-1]), 2, True))   # last resort: wider box, still the subject's borough
    k = int(cfg["fee_k"])
    cand, window = None, None
    for yrs, wf, wide in plan:
        lo_d = months_back(as_of, int(round(yrs * 12)))
        if not sf or wf >= 2:
            flo, fhi = 25.0, 1e9
        else:
            a, b = ((0.5, 2.0), (1 / 3, 3.0))[wf]
            flo, fhi = max(25.0, sf * a), sf * b
        m = base_mask & (A["day"] >= lo_d) & (A["front"] >= flo) & (A["front"] <= fhi)
        sel = None
        for box in BOXES + (WIDE_BOXES if wide else ()):
            mb = m & (A["lat"] >= lat - box) & (A["lat"] <= lat + box) & (A["lon"] >= lon - box * 1.3) & (A["lon"] <= lon + box * 1.3)
            sel = np.nonzero(mb)[0]
            if len(sel) >= int(cfg["min_candidates"]):
                break
        cand, window = sel, yrs
        if len(cand) >= k:
            break
    if cand is None or len(cand) < k:
        return None
    # features (engines/comps.features), vectorized
    lv = G["levels"].setdefault(as_of, nta_levels_for(A, as_of))
    s_lvl = lv.get(A["nta"][i])
    p = math.pi / 180
    clat, clon = A["lat"][cand], A["lon"][cand]
    x = np.sin((clat - lat) * p / 2) ** 2 + math.cos(lat * p) * np.cos(clat * p) * np.sin((clon - lon) * p / 2) ** 2
    dist = 6371000 * 2 * np.arcsin(np.sqrt(x)) / 1000
    s_bsf = max(A["bsf"][i] or 1, 1)
    c_bsf = np.maximum(np.where(A["bsf"][cand] > 0, A["bsf"][cand], 1), 1)
    fam_s = C.zoning_family(r["zonedist1"])
    c_lvl = np.array([lv.get(n_, np.nan) for n_ in A["nta"][cand]])
    s_ped = A["ped"][i]
    c_front = np.maximum(np.where(A["front"][cand] > 0, A["front"][cand], 1), 1)
    s_front = max(sf if sf else 1, 1)
    feats = {
        "dist_km": dist, "log_bsf_ratio": np.abs(np.log(c_bsf / s_bsf)), "far_diff": np.abs(A["far"][cand] - A["far"][i]),
        "same_family": (A["family"][cand] == fam_s).astype(float), "same_nta": ((A["nta"][cand] == A["nta"][i]) & (A["nta"][i] != "")).astype(float),
        "years_before": (as_of - A["day"][cand]) / 365.25, "log_ped_ratio": np.abs(np.log((A["ped"][cand] + 100) / (s_ped + 100))),
        "subway_diff_km": np.abs(A["subway"][cand] - A["subway"][i]) / 1000, "lots_in_sale": A["lots"][cand],
        "cand_far": A["far"][cand], "subject_far": np.full(len(cand), A["far"][i]), "cand_mih": A["mih"][cand],
        "subject_mih": np.full(len(cand), A["mih"][i]), "log_front_ratio": np.abs(np.log(c_front / s_front)),
        "permit_lag_years": (A["permit_day"][cand] - A["day"][cand]) / 365.25, "cand_vacant": A["vacant"][cand],
        "log_nta_level_ratio": np.where(np.isnan(c_lvl) | (s_lvl is None), 1.0, np.abs(np.log(c_lvl / (s_lvl or 1)))),
    }
    if A["has_pcs"][i]:
        d = np.abs(A["pcs"][cand] - A["pcs"][i][None, :])
        ok = A["has_pcs"][cand]
        feats["pca_dist"] = np.where(ok, np.sqrt(np.nansum(d * d, 1)), 99.0)
        for j in range(C.N_PC):
            feats[f"pc_d{j}"] = np.where(ok, d[:, j] if j < d.shape[1] else 0.0, 9.0)
    else:
        feats["pca_dist"] = np.full(len(cand), 99.0)
        for j in range(C.N_PC):
            feats[f"pc_d{j}"] = np.full(len(cand), 9.0)
    X = np.stack([feats[f_] for f_ in C.FEATURES], 1)
    sc = scorer(X)
    order = np.argsort(-sc, kind="stable")[:k]
    top_s = sc[order]
    w = np.exp((top_s - top_s.max()) / 0.6)
    w /= w.sum()
    norm = A["ppbsf"][cand[order]] / (np.array([mults.get(n_, 1.0) or 1.0 for n_ in A["nta"][cand[order]]]) * G["lotf"][cand[order]])
    base = float(np.exp(np.sum(w * np.log(np.maximum(norm, 1)))))
    return base, len(cand), window > float(cfg["window_years"])


def _init(A, cfg, mults, lm=None):
    """lm: a lot model to use instead of the live one (the held-out evaluation passes multiples fit before its cutoff)."""
    if lm is None:
        lotmult.reset()
        lm = lotmult.model()
    if "x" not in A:
        A["x"] = [lotmult.raw_x(r) for r in A["rows"]]
    lotf = np.ones(len(A["rows"]))            # no multiple on land $/BSF (2026-12-03): comps count at their own $/BSF
    G.update({"A": A, "cfg": cfg, "mults": {}, "levels": {}, "lotf": lotf})
    G["scorer"], _ = make_scorer()


def _work(idx):
    return [(i, fee_base(i)) for i in idx]


def fee_implied_fast(A, year_from: int, before: str | None, workers: int, mults: dict | None = None,
                     lm: dict | None = None) -> list[dict]:
    rows = A["rows"]
    pick = [i for i, r in enumerate(rows) if r["nta_code"] and r["first_permit_date"] and r["sale_year"] >= year_from
            and (before is None or r["sale_date"] < date.fromisoformat(before))]
    # everything the workers need is prepared HERE, before fork: workers never touch the database (a forked process
    # reusing the parent's pooled connection corrupts it)
    _init(A, params.setting("comp_rules"), mults if mults is not None else params.nta_multiples(), lm)
    for d in sorted({int(A["day"][i]) for i in pick}):
        G["levels"].setdefault(d, nta_levels_for(A, d))
    chunks = [pick[j::workers] for j in range(workers)]
    with mp.get_context("fork").Pool(workers) as pool:
        res = [x for part in pool.map(_work, chunks) for x in part]
    out = []
    for i, b in res:
        if not b or not b[0] or b[2]:
            continue
        r = rows[i]
        out.append({"sale_id": r["sale_id"], "nta_code": r["nta_code"], "sale_date": r["sale_date"],
                    "actual": float(r["price_per_bsf"]), "base": b[0], "x": A["x"][i],
                    "log_implied": math.log(float(r["price_per_bsf"]) / b[0])})
    return out


def check(A, n: int) -> float:
    """Compare against the slow, live path on n random sales. Returns the largest relative difference."""
    _init(A, params.setting("comp_rules"), params.nta_multiples())
    rng = random.Random(3)
    idx = [i for i, r in enumerate(A["rows"]) if r["nta_code"] and r["first_permit_date"] and r["sale_year"] >= 2018]
    worst = 0.0
    for i in rng.sample(idx, n):
        r = A["rows"][i]
        fast = fee_base(i)
        subj = subject_from_sale(r)
        slow = devsite.fee_ppbsf(subj, str(r["sale_date"]), exclude_bbl=subj["bbl"])
        if fast is None or len(slow["chosen"]) < 5:
            if not (fast is None and len(slow["chosen"]) < 5):
                raise SystemExit(f"mismatch on {r['sale_id']}: fast {fast} slow {len(slow['chosen'])} comps")
            continue
        worst = max(worst, abs(fast[0] - slow["base"]) / slow["base"])
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(2, mp.cpu_count() - 1))
    ap.add_argument("--check", type=int, default=40)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    A = load()
    print(f"loaded {len(A['rows'])} eligible sales in {time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    worst = check(A, a.check)
    print(f"identity check on {a.check} sales: max relative difference {worst:.2e} ({time.time() - t1:.1f}s)", flush=True)
    if worst > 1e-6:
        raise SystemExit("fast path disagrees with the live engine: not writing anything")
    if a.check_only:
        return
    # No multiple on land $/BSF (2026-12-03): retire the old fee multiples, then report the comps-only $/BSF error on
    # 2025-26 sales as a check (the comps' weighted average against the actual sale).
    ret = K.retire_fee_multiples("fast_calibrate")
    test = fee_implied_fast(A, 2025, None, a.workers)
    err = round(statistics.median(abs(x["log_implied"]) for x in test), 4) if test else None
    print(f"  fee comps-only check (2025-26, n={len(test)}): median |log error| {err}", flush=True)
    print(json.dumps({"retired": ret, "check_sales": len(test), "median_abs_log_error": err, "total_seconds": round(time.time() - t0)}, indent=1))

if __name__ == "__main__":
    main()
