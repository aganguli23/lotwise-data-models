"""Shared pieces of the refined land $/BSF model (2026-12-14): commercial sites only (dev_sites), each valued LEAD days before closing on
what was known that day. Everything is arrays: candidates, pair factors (subject against comp) and site factors (subject alone).
Run things from lotwise/final/api with PYTHONPATH=.:../models/refine"""
import bisect
import json
import math
import multiprocessing as mp
import os
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from lotwise import db, lot_profile as LP

LEAD = 90
D0 = date(2000, 1, 1)
D = lambda *a: (date(*a) - D0).days  # noqa: E731
FIRST, END = 2011, D(2025, 1, 1)                         # the model's sales: 2011 to 2024, the last year whose permits have had 2 full years to show up
CUT = D(2021, 1, 1)                                     # 80/20: older 80% to learn from, newest 20% (2021 to 2024) to test on
YEARS = [D(v, 1, 1) for v in range(2016, 2021)]         # pre-test years priced one at a time by models that only saw earlier sales
TUNE_TO = D(2019, 1, 1)                                 # settings are tuned on 2016 to 2018 and must hold on 2019 to 2020
CACHE = Path(__file__).resolve().parents[2] / "pipelines" / ".cache"
GROUPS = {"C": "walkup", "D": "elevator", "S": "mixed", "V": "vacant", "G": "garage", "E": "industrial", "F": "industrial", "L": "industrial", "K": "retail", "O": "office",
          "M": "institution", "W": "institution", "I": "institution", "H": "hotel"}
CLASSES = ["vacant", "garage", "industrial", "retail", "mixed", "walkup", "elevator", "office", "institution", "hotel", "other"]
group = lambda c: GROUPS.get(str(c or " ")[0].upper(), "other")  # noqa: E731
SLOW_DROP, SLOW_KEEP = ("acs_", "ctx_", "assess", "crime", "e_", "public_owner", "pt_", "mih"), ("pt_subway", "pt_parks")
BOXES, WIDE = (0.015, 0.03, 0.06), (0.12, 0.25)
A, CFG = {}, {"min_n": 25, "years": (2.0, 3.0, 5.0)}


FROM = int(os.environ.get("LOTWISE_FROM", 2003)); TAG = "" if FROM >= 2010 else "_03"      # LOTWISE_FROM=2003 reads the longer history


def load(start=2010):
    start = min(start, FROM)
    if db.pool._opened:                                  # loading a second time in one run: a closed pool cannot be opened again
        db.pool = type(db.pool)(db.pool.conninfo, open=False, kwargs=db.pool.kwargs)
    db.pool.open()
    R = db.all(f"""SELECT * FROM dev_sites{TAG} WHERE usable_for_model AND NOT ppbsf_outlier AND lat IS NOT NULL AND nta_code IS NOT NULL
                  AND first_permit_date IS NOT NULL AND sale_year >= %s ORDER BY sale_date, sale_id""", (start,))
    f = lambda k, d=0.0: np.array([float(r[k]) if r[k] is not None else d for r in R])  # noqa: E731
    dy = lambda k: np.array([(r[k] - D0).days for r in R])  # noqa: E731
    A.clear()
    A.update(id=np.array([r["sale_id"] for r in R]), bbl=np.array([r["primary_bbl"] for r in R]), boro=np.array([r["borough_name"] for r in R]), nta=np.array([r["nta_code"] for r in R]),
             day=dy("sale_date"), permit=dy("first_permit_date"), lat=f("lat"), lon=f("lon"), front=f("lotfront"), bsf=f("bsf"), far=f("max_far"), land=f("land_sf"), y=np.log(f("price_per_bsf")),
             price=f("sale_price"), lots=f("lots_in_sale", 1), subway=f("subway_dist_m"), fam=np.array([r["zoning_family"] for r in R]), cls=np.array([group(r["bldgclass_at_sale"]) for r in R]),
             gsf=f("bldgarea"), fmv=f("city_value"), fmv_land=f("assess_land"), built=f("year_built"), units=f("units_res"), owner=np.array([r["owner_type"] or "unknown" for r in R]),
             far_up=np.log(np.maximum(f("bsf_qah"), f("bsf")) / f("bsf")), overlay=f("overlay"), special=f("special"), split=f("split_zone"), fresh=np.array([bool(r["fresh"]) for r in R]), odd=np.array([bool(r.get("odd_price")) for r in R]), zone=np.array([r["zonedist1"] for r in R]))
    A["gsf"][A["cls"] == "vacant"] = 0
    A["ratio"] = np.minimum(A["gsf"] / A["bsf"], 4)     # floor area standing / buildable
    A["lbsf"], A["lland"], A["lfront"] = np.log(A["bsf"]), np.log(A["land"]), np.log(np.maximum(A["front"], 10))
    A["lav"] = np.where(A["fmv"] > 0, np.log(np.maximum(A["fmv"], 1) / A["bsf"]), np.nan)      # the city's market value per buildable SF
    ped = []                                            # DOT pedestrian counts through 2023, nearest spot
    for r in json.load(open(CACHE / "lead_test" / "ped.json")):
        c, y = (r.get("the_geom") or {}).get("coordinates"), {}
        for k, v in r.items():
            m = re.match(r"(?:may|jun|june|sept|oct)_?(\d{2})_", k)
            if m and int(m[1]) <= 23:
                try:
                    y.setdefault(int(m[1]), []).append(float(v))
                except (TypeError, ValueError):
                    pass
        if c and y:
            c = c if isinstance(c[0], (int, float)) else c[0]
            ped.append((c[1], c[0], np.mean(y[max(y)])))
    ped = A["spots"] = np.array(ped)
    A["lped"] = np.log(ped[((A["lat"][:, None] - ped[:, 0]) ** 2 + ((A["lon"][:, None] - ped[:, 1]) * .758) ** 2).argmin(1), 2] + 100)
    V = {r["sale_id"]: r["vec"] for r in db.all(f"SELECT sale_id, vec FROM lot_profiles_sites{TAG}")}
    cols = LP.columns()
    use = [j for j, c in enumerate(cols) if not c.startswith(SLOW_DROP) or c.startswith(SLOW_KEEP)]
    logs = set(json.loads(LP.PCA_PATH.read_text())["log_columns"])
    X = np.array([np.array(V[i], float)[use] for i in A["id"]])
    for j, u in enumerate(use):
        if cols[u] in logs:
            X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
    t = A["day"] < CUT - LEAD
    mu, sd = X[t].mean(0), X[t].std(0)
    ok = sd > 1e-9
    A["Z"], A["Zcols"], A["Zfit"] = np.clip((X[:, ok] - mu[ok]) / sd[ok], -10, 10), [cols[u] for u, k in zip(use, ok) if k], t
    A["zmu"], A["zsd"], A["logs"] = mu[ok], sd[ok], sorted(logs)
    _, sv, vt = np.linalg.svd(A["Z"][t], full_matrices=False)
    A["eig"], A["vt"] = sv ** 2 / t.sum(), vt
    A["pc"] = A["Z"] @ vt[:40].T
    # every building sale 2010+, for what the standing building is worth as a building, and each lot's own earlier sales
    b = buildings()
    A["bs"], A["own"] = b
    A["asis"] = np.full(len(R), np.nan)
    with mp.get_context("fork").Pool(12) as p:
        A["asis"] = np.array(p.map(_asis_self, range(len(R)), chunksize=100))
    db.pool.close()
    return A


def buildings():
    """({borough: (days, lat, lon, log $/SF of floor area, class)}, {lot: [(day, price)]})"""
    import sys
    sys.path.insert(0, str(CACHE.parent)); sys.path.insert(0, str(CACHE / "hist" / "lib"))
    f = CACHE / "err" / f"buildings{TAG}.npz"
    if not f.exists():
        import io
        import xlrd
        from datetime import timedelta
        num = lambda v: float(re.sub(r"[^\d.]", "", str(v)) or 0) if v not in (None, "") else 0.0  # noqa: E731
        loc = {str(r["bbl"]).split(".")[0]: (float(r["latitude"]), float(r["longitude"])) for r in json.load(open(CACHE / "pluto_full.json")) if r.get("latitude")}
        T = []
        for r in json.load(open(CACHE / "err" / "sales.json")):
            T.append((str(r.get("bbl") or "").split(".")[0], (date.fromisoformat(r["sale_date"][:10]) - D0).days, num(r["sale_price"]), num(r.get("gross_square_feet")), str(r.get("building_class_at_time_of") or "")))
        for g in (sorted((CACHE / "hist" / "old" / "sales").glob("*.xls")) if FROM < 2010 else []) + sorted((CACHE / "hist" / "sales").glob("*.xls")):
            s, h = xlrd.open_workbook(str(g), logfile=io.StringIO()).sheet_by_index(0), None
            for i in range(s.nrows):
                v = s.row_values(i)
                if h is None:
                    if str(v[0]).strip().upper() == "BOROUGH":
                        h = [" ".join(str(c).split()).upper() for c in v]
                    continue
                r = dict(zip(h, v))
                try:
                    T.append((f"{int(float(r['BOROUGH']))}{int(float(r['BLOCK'])):05d}{int(float(r['LOT'])):04d}", (date(1899, 12, 30) + timedelta(int(float(r["SALE DATE"]))) - D0).days,
                              float(r["SALE PRICE"]), num(r["GROSS SQUARE FEET"]), next(str(r[k]) for k in h if k.startswith("BUILDING CLASS AT TIME"))))
                except (ValueError, TypeError):
                    continue
        T = [t for t in T if t[2] > 100000 and not t[4].startswith("R") and t[0] in loc]
        np.savez(f, bbl=np.array([t[0] for t in T]), day=np.array([t[1] for t in T]), price=np.array([t[2] for t in T]), gsf=np.array([t[3] for t in T]), cls=np.array([group(t[4]) if t[4][:1] not in "AB" else "house" for t in T]),
                 lat=np.array([loc[t[0]][0] for t in T]), lon=np.array([loc[t[0]][1] for t in T]))
    z = np.load(f)
    own = defaultdict(list)
    for a, d, p in zip(z["bbl"], z["day"], z["price"]):
        own[str(a)].append((int(d), float(p)))
    ps = z["price"] / np.maximum(z["gsf"], 1)
    ok = (z["gsf"] > 300) & (ps > 30) & (ps < 5000)
    b1 = np.array([x[0] for x in z["bbl"]])
    return {k: tuple(z[c][ok & (b1 == k)] for c in ("day", "lat", "lon")) + (np.log(ps[ok & (b1 == k)]), z["cls"][ok & (b1 == k)]) for k in "12345"}, own


def asis_psf(boro_digit, cls, lat, lon, t):
    """Median log price per SF of floor area of the 15 nearest same-class building sales in the 2 years before t."""
    d, la, lo, p, c = A["bs"][boro_digit]
    k = np.nonzero((d < t) & (d >= t - 730) & (c == cls))[0]
    if len(k) < 5:
        return np.nan
    km = np.hypot((la[k] - lat) * 111.2, (lo[k] - lon) * 84.3)
    return float(np.median(p[k[np.argsort(km)[:15]]]))


def _asis_self(i):
    """What the standing building would fetch as a building, per buildable SF, 90 days before the lot sold."""
    if A["gsf"][i] < 300 or A["cls"][i] == "vacant":
        return np.nan
    return asis_psf(A["bbl"][i][0], A["cls"][i], A["lat"][i], A["lon"][i], A["day"][i] - LEAD) + math.log(A["gsf"][i] / A["bsf"][i])


def candidates(i, t, cfg=None):
    """Eligible comps for site i on day t: sold and permitted before t, same borough, similar frontage, nearest box with enough of them."""
    c = cfg or CFG
    base = (A["day"] < t) & (A["permit"] < t) & (A["boro"] == A["boro"][i]) & (A["bbl"] != A["bbl"][i])
    f = A["front"][i]
    plan = [(c["years"][0], w, False) for w in (0, 1, 2)] + [(y, 2, False) for y in c["years"][1:]] + [(c["years"][-1], 2, True)]
    for yrs, w, wide in plan:
        lo, hi = (25., 1e9) if not f or w == 2 else (max(25., f * (.5, 1 / 3)[w]), f * (2., 3.)[w])
        m = np.nonzero(base & (A["day"] >= t - yrs * 365.25) & (A["front"] >= lo) & (A["front"] <= hi))[0]
        dla, dlo, sel = np.abs(A["lat"][m] - A["lat"][i]), np.abs(A["lon"][m] - A["lon"][i]), m[:0]
        for b in BOXES + (WIDE if wide else ()):
            sel = m[(dla <= b) & (dlo <= 1.3 * b)]
            if len(sel) >= c["min_n"]:
                break
        if len(sel) >= 5:
            return sel, yrs, w
    return sel, 9., 3


def pool(i, t, cap=5.0, want=25, full=False):
    """Comp pool with a hard distance cap: never past `cap` km. Too few sales first loosens the frontage match, then goes back 3, then 5 years."""
    d = np.hypot((A["lat"] - A["lat"][i]) * 111.2, (A["lon"] - A["lon"][i]) * 84.3)
    base = np.nonzero((d <= cap) & (A["day"] < t) & (A["permit"] < t) & (A["boro"] == A["boro"][i]) & (A["bbl"] != A["bbl"][i]) & (A["front"] >= 25) & (A["day"] >= t - 5 * 365.25))[0]
    f, sel = A["front"][i], base[:0]
    for yrs, w in ((2, 0), (2, 1), (2, 2), (3, 2), (5, 2)):
        lo, hi = (25., 1e9) if not f or w == 2 else (max(25., f * (.5, 1 / 3)[w]), f * (2., 3.)[w])
        m = base[(A["day"][base] >= t - yrs * 365.25) & (A["front"][base] >= lo) & (A["front"][base] <= hi)]
        sel = m
        if not full and len(m) > want:                 # enough close by: no need to look at the far ones
            r = next(r for r in (1.7, 3.3, cap) if (d[m] <= r).sum() >= want or r == cap)
            sel = m[d[m] <= r]
        if len(sel) >= 8:
            return sel, float(yrs), w
    return sel, 5., 2


PAIR = ["dist_km", "years_before", "size_gap", "land_gap", "front_gap", "far_gap", "same_nta", "same_family", "same_zone", "price_level_gap", "subway_gap", "foot_gap", "permit_lag", "lots_in_sale",
        "comp_vacant", "same_class", "both_open_land", "built_gap", "assess_gap", "asis_gap", "profile_gap"] + [f"pc{j}" for j in range(40)]
HAND = {"dist_km": -.55, "size_gap": -.8, "far_gap": -.35, "same_family": .6, "same_nta": .5, "years_before": -.12, "foot_gap": -.3, "subway_gap": -.4}


def levels(t):
    """Trailing 2 year median log $/BSF per neighborhood, from sites already known on day t."""
    m = np.nonzero((A["day"] < t) & (A["day"] >= t - 730) & (A["permit"] < t))[0]
    u, inv = np.unique(A["nta"][m], return_inverse=True)
    return {n: float(np.median(A["y"][m][inv == k])) for k, n in enumerate(u) if (inv == k).sum() >= 3}


def km(i, c):
    return np.hypot((A["lat"][c] - A["lat"][i]) * 111.2, (A["lon"][c] - A["lon"][i]) * 84.3)


def pairs(i, c, t, lv):
    g = lambda k: np.abs(A[k][c] - A[k][i])  # noqa: E731
    nan0 = lambda v, d: np.where(np.isfinite(v), v, d)  # noqa: E731
    s = lv.get(A["nta"][i]); l = np.array([lv.get(n, np.nan) for n in A["nta"][c]])
    open_ = np.isin(A["cls"], ["vacant", "garage"])
    F = [km(i, c), (t - A["day"][c]) / 365.25, g("lbsf"), g("lland"), g("lfront"), g("far"), A["nta"][c] == A["nta"][i], A["fam"][c] == A["fam"][i], A["zone"][c] == A["zone"][i],
         nan0(np.abs(l - s), .5) if s is not None else np.full(len(c), .5), g("subway") / 1000, g("lped"), np.maximum(A["permit"][c] - A["day"][c], 0) / 365.25, A["lots"][c], A["cls"][c] == "vacant",
         A["cls"][c] == A["cls"][i], open_[c] & open_[i], g("ratio"), nan0(g("lav"), .7), nan0(np.abs(A["asis"][c] - A["asis"][i]), np.where(np.isfinite(A["asis"][c]) == np.isfinite(A["asis"][i]), .3, 1.)),
         np.sqrt(((A["pc"][c] - A["pc"][i]) ** 2).sum(1))]
    return np.column_stack([np.asarray(f, float) for f in F] + [np.abs(A["pc"][c] - A["pc"][i])])


LV = {}
POOL: dict = {}                                        # pool() settings; empty = the older box search


def _query(i):
    t = int(A["day"][i]) - LEAD
    c, yrs, w = pool(i, t, **POOL) if POOL else candidates(i, t)
    if len(c) < (4 if POOL else 5):
        return None
    return {"i": i, "t": t, "c": c, "yrs": yrs, "X": pairs(i, c, t, LV[t]).astype(np.float32), "y": A["y"][c], "a": A["y"][i]}


def queries(first=FIRST, end=END):
    idx = np.nonzero((A["day"] >= D(first, 1, 1)) & (A["day"] < end))[0]
    with mp.get_context("fork").Pool(12) as p:
        ts = sorted({int(A["day"][i]) - LEAD for i in idx})
        LV.update(zip(ts, p.map(levels, ts, chunksize=50)))
    with mp.get_context("fork").Pool(12) as p:
        return [q for q in p.map(_query, idx, chunksize=50) if q]


P = {k: j for j, k in enumerate(PAIR)}
WH = np.array([HAND.get(k, 0.) for k in PAIR])
med = lambda e: 100 * np.expm1(np.median(np.abs(e)))  # noqa: E731


def within(q, s, km_=5.):
    """scores with sales beyond 5 km ruled out (7.5, then 10 km where fewer than 5 sales are that close)"""
    d = q["X"][:, P["dist_km"]]
    for m in (km_, 1.5 * km_, 2 * km_, 1e9):
        if (d <= m).sum() >= 5:
            return np.where(d <= m, s, -1e9)
    return s


def blend(q, s, k=5, temp=.6, y=None):
    o = np.argsort(-s, kind="stable")[:k]
    w = np.exp((s[o] - s[o].max()) / temp)
    return float(w @ (q["y"] if y is None else y)[o] / w.sum())
