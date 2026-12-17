"""Pickers compared with the valuation made LEAD days before the sale and nothing in it that was not known then (2026-12-14).
Pricing to closing is taken as 90 days (the long end of 6 to 12 weeks), so each site is valued as of (sale date - LEAD days).

What a valuation may see, all as of that date:
  comps       sold and permit filed by then, 2 years back (optional RECORD days of deed recording delay, default 0)
  time, price levels   measured to that date, from sales that already qualified by then
  outliers    limits from sales known before the first test valuation; co-op resales dropped only once the second sale happened
  zoning      sites and comps rezoned later (DCP zoning map amendments) are left out, so today's zoning is the zoning of the time
  foot traffic   DOT counts through 2023
  lot profile    PCA refit on pre-test lots without assessments, surroundings, Census and facilities (only today's versions exist)
  training    only sales recorded and permitted before the FIRST test valuation date; tuning on the newest 15% of those
Run from lotwise/final/api: PYTHONPATH=.:../models:<dir with shapely> ../models/.venv/bin/python ../models/eval_v2/lead_time_test.py <dir with zma.json, ped.json> [LEAD] [RECORD] [START year] [SUBJECTS from year] [TEST from date]
START 2010 adds dev_site_sales_hist (pipelines/universe_2010.py): those sales carry the zoning and lot facts of their own year."""
import inspect, json, multiprocessing as mp, re, sys, warnings
from datetime import date, timedelta
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon
import fast_calibrate as FC
from lotwise.engines import comps as C, params
from lotwise.engines.ranker import BASELINE_WEIGHTS
warnings.filterwarnings("ignore", category=RuntimeWarning)

_a = sys.argv[1:] + [None] * 6
DIR, RECORD, SEEDS = _a[0], int(_a[2] or 0), range(5)
START, SUBJ = int(_a[3] or 2016), int(_a[4] or 0)          # first year of sales used; first year a sale is used as a training subject
D0 = date(2000, 1, 1); D = lambda *a: (date(*a) - D0).days
CUT = D(*map(int, (_a[5] or "2024-12-13").split("-"))); FAR = 10 ** 9
W = np.array([BASELINE_WEIGHTS.get(k, 0.0) for k in C.FEATURES]); F = {k: i for i, k in enumerate(C.FEATURES)}
P13 = [F[k] for k in ("dist_km", "years_before", "log_bsf_ratio", "far_diff", "log_front_ratio", "same_nta", "same_family", "log_nta_level_ratio",
                      "subway_diff_km", "log_ped_ratio", "permit_lag_years", "cand_vacant", "lots_in_sale")]
ALL = list(range(len(C.FEATURES))); DROP = ("acs_", "ctx_", "assess", "crime", "e_", "public_owner", "pt_")
KEEP = ("pt_subway", "pt_parks")

src = inspect.getsource(FC.fee_base).split("    sc = scorer(X)")[0].replace("def fee_base", "def feats")
for a, b in (('as_of = int(A["day"][i])', 'as_of = int(A["day"][i]) - OPT["lead"]'),
             ('(A["day"] < as_of)', '(A["day"] + OPT["rec"] < as_of) & (A["junk"] >= as_of) & ~A["bad"] & (A["rezoned"] <= as_of)')):
    assert src.count(a) == 1, a; src = src.replace(a, b)
src += '    return i, cand, X, window\n'
OPT = {"lead": 180, "rec": RECORD}; ns = dict(vars(FC)); ns["OPT"] = OPT; exec(src, ns); 
def feats(i): return ns["feats"](i)

def load():
    s = inspect.getsource(FC.load).replace('if r["usable_for_model"] and not r["ppbsf_outlier"] and r["lat"] is not None',
        'if (r["usable_for_model"] or r["exclude_reason"] == "coop_resale") and r["lat"] is not None and r["first_permit_date"] and r["price_per_bsf"]').replace("s.usable_for_model,", "s.usable_for_model, s.exclude_reason,")
    if START < 2016:
        s = s.replace("FROM dev_site_sales s LEFT JOIN comp_features", f"FROM (SELECT * FROM dev_site_sales UNION ALL SELECT * FROM dev_site_sales_hist WHERE usable_for_model AND sale_year >= {START}) s LEFT JOIN comp_features")
        assert "UNION ALL" in s
    n = dict(vars(FC)); exec(s, n); A = n["load"](); n_ = len(A["day"]); R = A["rows"]
    A["old"] = np.array([r["sale_year"] < 2016 for r in R])
    A["coop"] = np.array([r["exclude_reason"] == "coop_resale" for r in R])
    # co-op class resales: an ordinary looking sale until another sale of the lot shows up within 24 months
    allday = {}
    for r in FC.db.all("SELECT primary_bbl b, sale_date d, sale_id s FROM dev_site_sales UNION ALL SELECT primary_bbl, sale_date, sale_id FROM dev_site_sales_hist"): allday.setdefault(r["b"], []).append(((r["d"] - D0).days, r["s"]))
    A["junk"] = np.full(n_, FAR)
    for i in np.nonzero(A["coop"])[0]:
        o = [d for d, s in allday[R[i]["primary_bbl"]] if s != R[i]["sale_id"] and abs(d - A["day"][i]) <= 730]
        A["junk"][i] = max(A["day"][i], min(o)) if o else A["day"][i]
    # foot traffic, counts through 2023
    ped = []
    for r in json.load(open(f"{DIR}/ped.json")):
        c = (r.get("the_geom") or {}).get("coordinates"); y = {}
        for k, v in r.items():
            m = re.match(r"(?:may|jun|june|sept|oct)_?(\d{2})_", k)
            if m and int(m[1]) <= 23:
                try: y.setdefault(int(m[1]), []).append(float(v))
                except (TypeError, ValueError): pass
        if c and y: c = c if isinstance(c[0], (int, float)) else c[0]; ped.append((c[1], c[0], np.mean(y[max(y)])))
    ped = np.array(ped); d2 = (A["lat"][:, None] - ped[:, 0]) ** 2 + ((A["lon"][:, None] - ped[:, 1]) * .758) ** 2
    A["ped"] = ped[d2.argmin(1), 2]
    # latest zoning map change on the lot
    from shapely import STRtree, points
    from shapely.geometry import shape
    z = [(shape(f["geometry"]).buffer(0), (D0.fromtimestamp(f["properties"]["EFFECTIVE"] / 1000) - D0).days) for f in json.load(open(f"{DIR}/zma.json")) if f["geometry"] and f["properties"]["EFFECTIVE"] and f["properties"]["STATUS"] == "1"]
    a, b = STRtree([g for g, _ in z]).query(points(A["lon"], A["lat"]), predicate="within"); zd = np.array([d for _, d in z])
    A["rezoned"] = np.zeros(n_, int); np.maximum.at(A["rezoned"], a, zd[b]); A["rezoned"][A["old"]] = 0
    # floor (10% of the borough's trailing median) and 3 SD limits from what was known before the first test valuation
    A["bad"] = np.zeros(n_, bool); known = (A["day"] + RECORD < T0) & (A["permit_day"] < T0) & ~A["coop"]
    for bo in set(A["boro"]):
        for era in (A["old"], ~A["old"]):
            m = (A["boro"] == bo) & era; x = A["ppbsf"][m & known]
            if m.any(): A["bad"] |= m & (np.abs(A["ppbsf"] - x.mean()) > 3 * x.std())
        m = A["boro"] == bo
        for i in np.nonzero(m & A["coop"])[0]:
            p = A["ppbsf"][m & ~A["coop"] & (A["day"] < A["day"][i]) & (A["day"] >= A["day"][i] - 730)]
            A["bad"][i] |= len(p) == 0 or A["ppbsf"][i] < .1 * np.median(p)
    A["flagged"] = np.array([bool(r["ppbsf_outlier"]) for r in R])
    # lot profile from slow changing facts only
    from lotwise import lot_profile as LP
    cols = LP.columns(); use = [j for j, c in enumerate(cols) if not c.startswith(DROP) or c.startswith(KEEP)]; logs = set(LP.pca()["log_columns"])
    V = {r["bbl"]: r["vec"] for r in FC.db.all("SELECT bbl, vec FROM lot_profiles")}
    VH = {r["sale_id"]: r["vec"] for r in FC.db.all("SELECT sale_id, vec FROM lot_profiles_hist")} if START < 2016 else {}
    vec = [VH.get(i) if old else V.get(b) for i, b, old in zip(A["sale_id"], A["bbl"], A["old"])]
    has = np.array([v is not None for v in vec]); X = np.array([np.array(v, float)[use] if v is not None else np.zeros(len(use)) for v in vec])
    for j, u in enumerate(use):
        if cols[u] in logs: X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
    t = has & known; mu, sd = X[t].mean(0), X[t].std(0); ok = sd > 1e-9; Z = np.clip((X[:, ok] - mu[ok]) / sd[ok], -10, 10)
    _, _, vt = np.linalg.svd(Z[t], full_matrices=False); pc = Z @ vt[:C.N_PC].T; pc[~has] = np.nan; A["pcs"], A["has_pcs"] = pc, has
    A["pca"] = {"columns": [cols[u] for u, k in zip(use, ok) if k], "mean": mu[ok].tolist(), "std": sd[ok].tolist(), "components": vt[:C.N_PC].tolist(), "clip": 10}
    print(f"lot profile: {ok.sum()} of {len(cols)} facts kept; {A['coop'].sum()} co-op resales back in until known")
    return A

def prep(A):
    FC.G.update({"A": A, "cfg": params.setting("comp_rules"), "mults": {}, "levels": {}, "lotf": np.ones(len(A["day"])), "scorer": None})
    pick = [i for i, r in enumerate(A["rows"]) if r["sale_year"] >= (SUBJ or START) and A["nta"][i] and not A["coop"][i]]
    for d in sorted({int(A["day"][i]) - OPT["lead"] for i in pick}):
        ok = (A["day"] + OPT["rec"] < d) & (A["permit_day"] < d) & (A["junk"] >= d) & ~A["bad"] & (A["rezoned"] <= d)
        FC.G["levels"][d] = FC.nta_levels_for({k: A[k][ok] for k in ("day", "nta", "ppbsf")}, d)
    with mp.get_context("fork").Pool(12) as p: q = [x for x in p.map(feats, pick, chunksize=40) if x]
    ly = np.log(np.maximum(A["ppbsf"], 1))
    return sorted(({"i": i, "c": c, "X": X, "wide": w > 2, "y": ly[c], "t": ly[i], "h": X @ W, "day": int(A["day"][i])} for i, c, X, w in q), key=lambda q: (q["day"], q["i"]))

def err(q, s, temp=.6, signed=False):
    o = np.argsort(-s, kind="stable")[:5]; w = np.exp((s[o] - s[o].max()) / temp); e = float((w / w.sum() * q["y"][o]).sum() - q["t"]); return e
def errs(qs, f, temp=.6): return np.array([err(q, f(q), temp) for q in qs])
med = lambda e: 100 * np.expm1(np.median(np.abs(e)))

def regress(tr, cols, hand, l2):
    X = np.concatenate([q["X"][:, cols] for q in tr]); mu, sd = X.mean(0), X.std(0); sd[sd < 1e-9] = 1; Z = (X - mu) / sd
    Y = np.concatenate([q["y"] for q in tr]); H = np.concatenate([q["h"] for q in tr]) / .6 * hand; n = np.array([len(q["y"]) for q in tr])
    st, qi, t = np.r_[0, np.cumsum(n)[:-1]], np.repeat(np.arange(len(tr)), n), np.array([q["t"] for q in tr])
    def f(b):
        s = H - Z @ b; e = np.exp(s - np.maximum.reduceat(s, st)[qi]); w = e / np.add.reduceat(e, st)[qi]; p = np.add.reduceat(w * Y, st)
        return ((p - t) ** 2).mean() + l2 * (b ** 2).sum(), 2 * (-(w * (Y - p[qi]) * (p - t)[qi]) @ Z) / len(tr) + 2 * l2 * b
    b = minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B", options={"maxiter": 800}).x
    return lambda q: .6 * (q["h"] / .6 * hand - ((q["X"][:, cols] - mu) / sd) @ b)
def fit_reg(tr, v, cols, hand):
    g = {l: med(errs(tr[v:], regress(tr[:v], cols, hand, l))) for l in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, .1, .3, 1.)}; l = min(g, key=g.get); return regress(tr, cols, hand, l), g[l]

def fit_cat(tr, v, cols, hand, seed):
    from catboost import CatBoostRanker, Pool
    lab = lambda e: np.select([e < .1, e < .2, e < .35, e < .6], [4, 3, 2, 1], 0)
    def pool(qs): return Pool(np.concatenate([q["X"][:, cols] for q in qs]), np.concatenate([lab(abs(q["y"] - q["t"])) for q in qs]), group_id=np.repeat(np.arange(len(qs)), [len(q["y"]) for q in qs]), baseline=np.concatenate([q["h"] for q in qs]) if hand else None)
    kw = dict(loss_function="YetiRank", depth=5, l2_leaf_reg=10, learning_rate=.05, random_seed=seed, verbose=0, thread_count=12)
    m = CatBoostRanker(iterations=800, od_type="Iter", od_wait=80, **kw); m.fit(pool(tr[:v]), eval_set=pool(tr[v:]), use_best_model=True)
    f0 = lambda q: q["h"] * hand + m.predict(q["X"][:, cols]); val = med(errs(tr[v:], f0))
    m2 = CatBoostRanker(iterations=max(m.tree_count_, 1), **kw); m2.fit(pool(tr))      # same size, refit on all training sales like the regression
    return (lambda q: q["h"] * hand + m2.predict(q["X"][:, cols])), val, m.tree_count_, m2

def split(lead):
    """(training sites, test sites, start of the validation slice, data)"""
    global T0
    T0 = CUT - lead; OPT["lead"] = lead; A = load(); qs = prep(A)
    asof_ok = lambda q: A["rezoned"][q["i"]] <= q["day"] - lead
    tr = [q for q in qs if q["day"] + RECORD < T0 and A["permit_day"][q["i"]] < T0 and not q["wide"] and len(q["c"]) >= 5 and not A["bad"][q["i"]] and asof_ok(q)]
    return tr, [q for q in qs if q["day"] >= CUT], int(len(tr) * .85), A

def study(lead):
    tr, te, v, A = split(lead); asof_ok = lambda q: A["rezoned"][q["i"]] <= q["day"] - lead
    ix = np.array([q["i"] for q in te])
    print(f"\n=== lead {lead} days: train {len(tr)} (to {D0 + timedelta(tr[-1]['day'])}), test {len(te)}")
    used = np.concatenate([q["c"] for q in te]); ref = np.repeat([q["day"] - lead for q in te], [len(q["c"]) for q in te])
    print("eligible comps not yet recorded / permitted / own lot / rezoned later:", (A["day"][used] + RECORD >= ref).sum(), (A["permit_day"][used] >= ref).sum(), (A["bbl"][used] == np.repeat(A["bbl"][ix], [len(q["c"]) for q in te])).sum(), (A["rezoned"][used] > ref).sum())
    E, VAL = {}, {}
    rg = [np.random.default_rng(100 + s) for s in range(20)]; E["Random"] = np.array([errs(te, lambda q, r=r: r.random(len(q["y"]))) for r in rg])
    VAL["Random"] = np.mean([med(errs(tr[v:], lambda q, r=r: r.random(len(q["y"])))) for r in rg[:5]])
    E["Hand-set only"] = errs(te, lambda q: q["h"])[None]; VAL["Hand-set only"] = med(errs(tr[v:], lambda q: q["h"]))
    for nm, cols, hand in (("Regression only, 13 Xs", P13, 0), ("Regression only, 58 Xs", ALL, 0), ("Hand-set + regression, 13 Xs", P13, 1), ("Hand-set + regression, 58 Xs", ALL, 1)):
        f, VAL[nm] = fit_reg(tr, v, cols, hand); E[nm] = errs(te, f)[None]
    for nm, cols, hand in (("CatBoost only, 58 Xs", ALL, 0), ("Hand-set + CatBoost, 58 Xs", ALL, 1)):
        r = [fit_cat(tr, v, cols, hand, s) for s in SEEDS]; E[nm] = np.array([errs(te, f) for f, *_ in r]); VAL[nm] = np.mean([x[1] for x in r]); print(nm, "trees", [x[2] for x in r], flush=True)
    boro = A["boro"][ix]; core = ~A["flagged"][ix] & np.array([asof_ok(q) for q in te]); mb = np.isin(boro, ["Manhattan", "Brooklyn"])
    print("rezoned after valuation date, left out:", (~np.array([asof_ok(q) for q in te])).sum(), "| extreme price:", A["flagged"][ix].sum())
    M = {k: np.abs(e).mean(0) for k, e in E.items()}         # per sale error, averaged over draws or seeds
    for g, m in (("ALL", core), ("MN+BK", core & mb), ("every usable sale", np.ones(len(te), bool)), *[(b, core & (boro == b)) for b in sorted(set(boro))]):
        print(f"\n{g} n={m.sum()}")
        for k, e in E.items():
            s = [med(x[m]) for x in e]; a = M[k][m]
            print(f"  {k:30s} miss {100*np.expm1(np.median(a)):5.1f}  runs {min(s):.1f}-{max(s):.1f}  in25 {100*np.mean(np.expm1(np.abs(e[:, m])) <= .25):.0f}%  lean {np.mean([100*np.expm1(np.median(x[m])) for x in e]):+.1f}  val {VAL[k]:.1f}")
        if g in ("ALL", "MN+BK"):
            K = ["Random", "Hand-set only", "Regression only, 13 Xs", "Hand-set + regression, 13 Xs", "CatBoost only, 58 Xs", "Hand-set + CatBoost, 58 Xs"]
            for a in range(len(K)):
                for b in range(a): x, y = M[K[a]][m], M[K[b]][m]; print(f"    {K[a]} vs {K[b]}: closer {100*np.mean(x < y):.0f}%, p {wilcoxon(x, y).pvalue:.2g}")
    np.savez(f"{DIR}/lead{lead}_rec{RECORD}_from{START}_s{SUBJ}_t{CUT}.npz", ids=A["sale_id"][ix], core=core, boro=boro, **{k.replace(" ", "_"): e for k, e in E.items()})

if __name__ == "__main__":
    study(int(sys.argv[2]) if len(sys.argv) > 2 else 90)
