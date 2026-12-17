"""Data for the area models (2026-12-14): every site with every sale that could ever be its comp (same borough, 5 km, 5 years, already sold and
permitted), and the gaps between them. Pools, weights and adjustments are then just masks and array math on top. Built on refine/core.py."""
import multiprocessing as mp, sys
from datetime import date
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refine"))
import core as K
from core import A, CUT, LEAD, D, PAIR, P, med  # noqa: F401
NOW = date.today().year + (date.today().month >= 10)      # from October on, next January's model can be trained: it only learns from what was known 90 days before. It is phased in from November 1 (land.blend)
#                              # the yearly retrain rolls everything forward: sales count up to the last year whose permits have had 2 years to show up
END = D(NOW - 1, 1, 1)
AREAS = ("Manhattan", "Brooklyn", "Other boroughs")
GAPS = PAIR[:21] + ["fundamentals_gap"]                                             # the 40 profile components failed the noise test as a group and are summed in profile_gap
ALIKE = {"same_nta", "same_family", "same_zone", "same_class", "both_open_land"}     # 1 = alike, so more is better
# what an appraiser would say each gap is worth, per standard deviation, written down for all 22 before looking at any error
TIER = {"dist_km": .4, "price_level_gap": .4, "fundamentals_gap": .4, "size_gap": .25, "years_before": .25, "assess_gap": .25, "asis_gap": .25, "far_gap": .25, "same_class": .25, "same_zone": .25}
LOGIC = np.array([(-1 if g in ALIKE else 1) * TIER.get(g, .1) for g in GAPS]); SIGN = np.sign(LOGIC)

def area(boro): return np.where(boro == "Manhattan", 0, np.where(boro == "Brooklyn", 1, 2))

def _site(i):
    t = int(A["day"][i]) - LEAD; d = np.hypot((A["lat"] - A["lat"][i]) * 111.2, (A["lon"] - A["lon"][i]) * 84.3)
    c = np.nonzero((d <= 5) & (A["day"] < t) & (A["day"] >= t - 1826) & (A["permit"] < t) & (A["boro"] == A["boro"][i]) & (A["bbl"] != A["bbl"][i]) & (A["front"] >= 25))[0]
    return {"i": i, "t": t, "c": c, "X": K.pairs(i, c, t, K.LV[t])[:, :21].astype(np.float32), "y": A["y"][c], "a": A["y"][i]}

def sites(first=2011, end=END):
    first = K.FROM if first == 2010 else first; K.load(2010); idx = np.nonzero((A["day"] >= D(first, 1, 1)) & (A["day"] < end))[0]; ts = sorted({int(A["day"][i]) - LEAD for i in idx})
    with mp.get_context("fork").Pool(12) as p: K.LV.update(zip(ts, p.map(K.levels, ts, chunksize=50)))
    with mp.get_context("fork").Pool(12) as p: Q = p.map(_site, idx, chunksize=40)
    i = np.array([q["i"] for q in Q]); return Q, i, A["day"][i], np.maximum(A["day"][i], A["permit"][i]), area(A["boro"][i])

def pool(q, cap, win):
    """mask of the comps inside `cap` km and `win` years; too few first loosens the frontage match, then goes back further, then (only then) out to 5 km"""
    d, age, f = q["X"][:, 0], q["X"][:, 1], A["front"][q["i"]]; fr = A["front"][q["c"]]; m = np.zeros(len(d), bool)
    for c in dict.fromkeys((cap, 5.)):
        for y, w in ((win, 0), (win, 1), (win, 2), (win + 1, 2), (5, 2)):
            lo, hi = (25., 1e9) if not f or w == 2 else (max(25., f * (.5, 1 / 3)[w]), f * (2., 3.)[w]); m = (d <= c) & (age <= y) & (fr >= lo) & (fr <= hi)
            if m.sum() > 25: m &= d <= next(r for r in (1.7, 3.3, 9.) if (m & (d <= r)).sum() >= 25)
            if m.sum() >= 8: return m
        if m.sum() >= 4: return m
    return m
