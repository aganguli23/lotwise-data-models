"""Recursive error study (2026-12-14). Each round: (1) relate what is left of the 2016 to 2018 errors to facts about the site and its comps, (2) try every
fix that study points to plus the standard comp grid changes, city wide and per area, (3) keep the best one only if it helps on 2016 to 2018
(one sided p < .05) AND still helps on 2019 to 2020 (p < .20), (4) start over on the new errors. Stops when nothing passes.
A fix may only change which comps are used, their weights, or each comp's adjustment. Adjustment lines are learned per year from earlier sales only
and carry no intercept: a comp identical to the site is never moved.      rounds.py   pre-test only      rounds.py test   also 2021 to 2024, once"""
import json, pickle, sys
import multiprocessing as mp
import numpy as np
from scipy.stats import spearmanr, t as tdist, wilcoxon
from recipe import *
PRE, TEST = range(2016, 2021), range(2021, 2025); MID = D(2019, 1, 1)
REC = {0: ("logic", .75, 5., 3, 0), 1: ("logic", .75, 5., 3, 0), 2: ("area", .75, 5., 2, 0)}     # the recipes picked for 2021 to 2026
BASE = {"share": .75, "limit": .3, "temp": 1., "odd": 0., "least": 4, "most": 8, "worth": .1, "median": 0, "trend": 0., "cap": 5., "win": None, "sizes": 0., "extra": ()}
LINES_ = {"size": "lbsf", "land area": "lland", "frontage": "lfront", "density": "far", "bonus density": "far_up", "built ratio": "ratio", "as-is building value": "asis", "city valuation": "lav", "lots in sale": "lots", "subway distance": "subway", "foot traffic": "lped",
          "commercial overlay": "overlay", "special district": "special", "split zone": "split", "homes on lot": "units", "vacant lot": "_vac", "neighborhood price level": "_lvl", "much bigger than comps": "_big", "much smaller than comps": "_small", "taller zoning, squared": "_far2"}
OTHER = ["comps disagree", "comp distance", "comp age", "comps differ", "pool size", "site size", "site density", "site vacant", "no as-is value", "market trend", "price level known", "site value level"]
FIX = {"down-weight oddly priced comps (mild)": {"odd": .5}, "down-weight oddly priced comps (strong)": {"odd": 1.}, "weighted median of comps": {"median": 1}, "sharper weights": {"temp": 1.5}, "flatter weights": {"temp": .6}, "up to 6 comps": {"most": 6}, "at least 6 comps": {"least": 6},
       "full fundamentals adjustment": {"share": 1.}, "half adjustment": {"share": .5}, "adjustment limit 50%": {"limit": .4}, "adjustment limit 22%": {"limit": .2}, "half of the market trend": {"trend": .5}, "full market trend": {"trend": 1.}, "3 km cap": {"cap": 3.}, "2 km cap": {"cap": 2.}, "1 year of comps more": {"win": 1}, "1 year of comps less": {"win": -1},
       "comps within 4x in size": {"sizes": 4.}, "comps within 2.5x in size": {"sizes": 2.5}, "size in the weights": {"extra": (("size_gap", .25),)}, "class in the weights": {"extra": (("same_class", -.25),)}, "built ratio in the weights": {"extra": (("built_gap", .25),)}, "subway in the weights": {"extra": (("subway_gap", .15),)}, "same neighborhood in the weights": {"extra": (("same_nta", -.25),)}, "same zoning in the weights": {"extra": (("same_zone", -.2),)}}
key = lambda o: json.dumps(o, sort_keys=True)

def setup(years):
    Z = pickle.load(open(OUT, "rb")); Q, i, day, known, ar = sites(2010); assert (i == Z["i"]).all(); h = Z["H"]["CatBoost"]
    W.update(Q=Q, day=day, known=known, ar=ar, i=i, H={"CatBoost": h}, pick={v: ["CatBoost", p[1]] for v, p in Z["pick"].items()}, TR=S2.trend_table([q["t"] for q in Q]), vac=(A["cls"] == "vacant").astype(float))
    with mp.get_context("fork").Pool(12) as p: W["M"] = dict(p.map(_wt, [(v, r) for v in years for r in range(3)], chunksize=1))
def _wt(j): v, r = j; return j, weights(v, r, CONF.index(REC[r]))

def one(a, v, o):
    """(error of the base grid, what lines can use: site minus weighted comps, other facts) for site a with year v's model and options o"""
    q, r = W["Q"][a], W["ar"][a]; h, G = W["H"]["CatBoost"], W["pick"][v][1]; mu, sd, b = W["M"][v, r]; i, t = q["i"], q["t"]; m = pool(q, o["cap"], REC[r][3] + (o["win"] or 0)); c = q["c"]
    if o["sizes"]: z = m & (q["X"][:, P["size_gap"]] <= np.log(o["sizes"])); m = z if z.sum() >= 6 else m
    if not m.any(): return None                        # a site of 2012 with no earlier sale around it
    c = c[m]; XX = q["X"][m]; g = h[i] - h[c]; ok = np.isfinite(g); g = np.where(ok, g, 0); F = np.column_stack([XX, np.where(ok, np.abs(g), .35)]); s = -((F[:, G] - mu) / sd) @ b
    for n, pt in o["extra"]: s = s - pt / .6 * (F[:, GAPS.index(n)] - (x := W["ms"][n])[0]) / x[1]
    s = s * o["temp"]; odd = np.where(ok & np.isfinite(h[c]), A["y"][c] - h[c], 0); s = s - o["odd"] * np.maximum(np.abs(odd) - .5, 0) * 2; tr = W["TR"].get((A["boro"][i], t // 30), 0.); age = XX[:, 1]; y = A["y"][c] + o["limit"] * np.tanh(o["share"] * g / o["limit"]) + o["trend"] * tr * age
    k = np.argsort(-s, kind="stable"); w = np.exp(s[k] - s[k[0]]); n = int(np.clip((w >= o["worth"]).sum(), o["least"], o["most"])); k, w = k[:n], w[:n] / w[:n].sum(); yy = y[k]; val = float(w @ yy)
    if o["median"]: z = np.argsort(yy); cw = np.cumsum(w[z]) - w[z] / 2; val = float(np.interp(.5, cw, yy[z]))
    c = c[k]; lv = K.LV[t]; L = []
    for nm in LINES_.values():
        if nm == "_lvl": s0, sc = lv.get(A["nta"][i], np.nan), np.array([lv.get(x, np.nan) for x in A["nta"][c]])
        elif nm == "_vac": s0, sc = W["vac"][i], W["vac"][c]
        elif nm in ("_big", "_small"): d = A["lbsf"][i] - A["lbsf"][c]; L.append(float(w @ (np.maximum(d - 1, 0) if nm == "_big" else np.maximum(-d - 1, 0)))); continue
        elif nm == "_far2": d = A["far"][i] - A["far"][c]; L.append(float(w @ (np.sign(d) * np.minimum(d ** 2, 50)))); continue
        else: s0, sc = A[nm][i], A[nm][c]
        u = np.isfinite(sc); L.append(float((w[u] * (s0 - sc[u])).sum() / w[u].sum()) if np.isfinite(s0) and u.any() else 0.)
    return val - q["a"], L, [float(np.sqrt(w @ (yy - val) ** 2)), float(w @ XX[k, 0]), float(w @ age[k]), float(w @ np.abs(g[k])), len(s), A["lbsf"][i], min(A["far"][i], 15), W["vac"][i], float(~np.isfinite(A["asis"][i])), tr, float(A["nta"][i] in lv), val]

def _job(j):
    v, r, o, learn_too = j; day, ar = W["day"], W["ar"]; now = (ar == r) & (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1)); T = (ar == r) & learn(v, day, W["known"]) & (day >= D(2012, 1, 1)) if learn_too else now & False
    ids = np.nonzero(now | T)[0]; R = [one(a, v, o) for a in ids]; ids = np.array([a for a, x in zip(ids, R) if x]); R = [x for x in R if x]; return (v, r, key(o), learn_too), (ids, now[ids], np.array([x[0] for x in R]), np.array([x[1] for x in R]), np.array([x[2] for x in R]))
MEMO = {}
def need(jobs, pl):
    jobs = [j for j in jobs if (j[0], j[1], key(j[2]), True) not in MEMO and (j[0], j[1], key(j[2]), j[3]) not in MEMO]
    for k, x in pl.imap_unordered(_job, jobs): MEMO[k] = x
def get(v, r, o, lt): return MEMO.get((v, r, key(o), True)) or MEMO[v, r, key(o), lt]

def line(X, e, pen=.05):
    """robust ridge of what is missing (actual minus value) on the differences"""
    lo, hi = np.quantile(X, .01, 0), np.quantile(X, .99, 0); Z = np.clip(X, lo, hi); sd = np.where(Z.std(0) > 1e-9, Z.std(0), 1); Z = Z / sd; y = np.clip(-e, -1, 1); C = Z - Z.mean(0); b = np.linalg.solve(C.T @ C / len(C) + pen * np.eye(Z.shape[1]), C.T @ (y - y.mean()) / len(C)); return lo, hi, b / sd

def errors(state, years):
    """errors by site for a state = ({area: options}, [(line, scope)])"""
    O, Ls = state; e = np.full(len(W["day"]), np.nan)
    for v in years:
        add = {}
        for r in range(3):
            ids, now, err, X, _ = get(v, r, O[r], bool(Ls)); e[ids[now]] = err[now]; add[r] = np.zeros(now.sum())
        for sc in sorted({s for _, s in Ls}):
            cols = [list(LINES_).index(n) for n, s in Ls if s == sc]; rs = range(3) if sc == 3 else [sc]; B = [get(v, r, O[r], True) for r in rs]; lo, hi, b = line(np.concatenate([x[3][~x[1]][:, cols] for x in B]), np.concatenate([x[2][~x[1]] for x in B]))
            for r, x in zip(rs, B): add[r] += np.clip(x[3][x[1]][:, cols], lo, hi) @ b
        for r in range(3): ids, now, *_ = get(v, r, O[r], bool(Ls)); e[ids[now]] += .3 * np.tanh(add[r] / .3)
    return e

def study(e, state, years, say_=True):
    """rank correlation of the signed error (value minus price) and of its size with every fact, over quarters, false discovery controlled"""
    names = list(LINES_) + OTHER; F = np.full((len(e), len(names)), np.nan)
    for v in years:
        for r in range(3): ids, now, _, X, Y = get(v, r, state[0][r], bool(state[1])); F[ids[now]] = np.hstack([X[now], Y[now]])
    out = []; q = W["day"] // 91
    for sc in (3, 0, 1, 2):
        for kind, t in (("lean", e), ("size", np.abs(e))):
            m = np.isfinite(e) & (W["day"] < MID) & ((W["ar"] == sc) | (sc == 3)); per = q if sc else q // 2; C = np.array([[spearmanr(F[m & (per == u), j], t[m & (per == u)])[0] if np.std(F[m & (per == u), j]) > 0 else np.nan for j in range(len(names))] for u in np.unique(per[m]) if (m & (per == u)).sum() >= 10]); n = np.isfinite(C).sum(0); mean = np.nanmean(C, 0); T = mean / (np.nanstd(C, 0, ddof=1) / np.sqrt(np.maximum(n, 2))); p = np.where(n > 4, 2 * tdist.sf(np.abs(T), np.maximum(n - 1, 1)), 1.); p = np.nan_to_num(p, nan=1.); o = np.argsort(p); fd = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]; f = np.empty(len(p)); f[o] = fd
            out += [(sc, kind, names[j], mean[j], f[j]) for j in range(len(names)) if f[j] < .10]
    if say_:
        for sc in (3, 0, 1, 2):
            for kind in ("lean", "size"): x = [f"{n} {c:+.2f}" for s, k, n, c, _ in sorted(out, key=lambda z: z[4]) if s == sc and k == kind]; print(f"   {'city' if sc == 3 else AREAS[sc]:15s} {kind}: {', '.join(x) or 'nothing reliable'}")
    return out

g_ = lambda x: 100 * np.expm1(np.nanmedian(np.abs(x)))
def better(new, old, m, scope=None):
    a, b = np.abs(new[m]), np.abs(old[m]); d = b - a; ok = np.isfinite(d) & (np.abs(d) > 1e-12); return float(np.nanmean(d)), (wilcoxon(d[ok], alternative="greater").pvalue if ok.sum() > 10 else 1.)

def main():
    test = "test" in sys.argv; setup(list(PRE) + (list(TEST) if test else [])); X = np.concatenate([q["X"][:, :21] for q in W["Q"][::5]]); W["ms"] = {n: (X[:, j].mean(), X[:, j].std()) for j, n in enumerate(GAPS[:21])}
    global MEMO; day, ar = W["day"], W["ar"]; f = K.CACHE / "err" / "rounds.json"
    if not test:
        tune, conf = (day >= D(2016, 1, 1)) & (day < MID), (day >= MID) & (day < CUT); state = ({r: dict(BASE) for r in range(3)}, []); log, tried = [], 0
        with mp.get_context("fork").Pool(13) as pl:
            need([(v, r, BASE, True) for v in PRE for r in range(3)], pl); e = errors(state, PRE); print(f"START 2016 to 2018 {g_(e[tune]):.1f}% ({np.nanmean(np.abs(e[tune])):.4f}), 2019 to 2020 {g_(e[conf]):.1f}% ({np.nanmean(np.abs(e[conf])):.4f})")
            for rd in range(1, 9):
                print(f"\nROUND {rd}: what is still linked to the 2016 to 2018 errors"); S = study(e, state, PRE); C = []
                for sc, kind, n, _, _ in S:
                    if kind == "lean" and n in LINES_ and (n, sc) not in state[1]: C.append((f"adjust for {n}", sc, (state[0], state[1] + [(n, sc)])))
                for n, ch in FIX.items():
                    for sc in (3, 0, 1, 2):
                        O = {r: ({**o, **({"extra": o["extra"] + ch["extra"]} if "extra" in ch else ch)} if sc in (3, r) else o) for r, o in state[0].items()}
                        if any(key(O[r]) != key(state[0][r]) for r in O) and not any(x in state[0][r]["extra"] for x in ch.get("extra", ()) for r in O if sc in (3, r)): C.append((n, sc, (O, state[1])))
                jobs = {(v, r, key(s[0][r]), bool(s[1])): (v, r, s[0][r], bool(s[1])) for _, _, s in C for v in PRE for r in range(3)}; need(list(jobs.values()), pl); T = []
                for n, sc, s in C: x = errors(s, PRE); d1, p1 = better(x, e, tune); d2, p2 = better(x, e, conf); T.append((d1, p1, d2, p2, n, sc, s, x))
                tried += len(T); T.sort(key=lambda z: -z[0]); print(f"   {len(T)} fixes tried, best on 2016 to 2018:")
                for d1, p1, d2, p2, n, sc, *_ in T[:7]: print(f"     {n} ({'city' if sc == 3 else AREAS[sc]}): gain {d1:+.4f} (p {p1:.3f}), then {d2:+.4f} (p {p2:.2f}) on 2019 to 2020")
                win = next((z for z in T if z[0] > 0 and z[1] < .05 and z[2] > 0 and z[3] < .20), None)
                if not win: print("   nothing passes both periods. Stop."); break
                state, e = win[6], win[7]; log.append([win[4], win[5], *map(float, win[:4])]); print(f"   KEEP {win[4]} ({'city' if win[5] == 3 else AREAS[win[5]]}) -> {g_(e[tune]):.1f}% and {g_(e[conf]):.1f}%")
        print("\ntried in all", tried); json.dump({"options": {str(k): v for k, v in state[0].items()}, "lines": state[1], "log": log, "tried": tried}, open(f, "w")); return
    s = json.load(open(f)); fixo = lambda o: {**o, "extra": tuple(map(tuple, o["extra"]))}; path = ({r: fixo(s["options"][str(r)]) for r in range(3)}, [tuple(x) for x in s["lines"]]); start = ({r: dict(BASE) for r in range(3)}, [])
    steps = [start]
    for n, sc, *_ in s["log"]:
        O, L = steps[-1]
        if n.startswith("adjust for "): steps.append((O, L + [(n[11:], sc)])); continue
        ch = FIX[n]; steps.append(({r: ({**o, **({"extra": o["extra"] + ch["extra"]} if "extra" in ch else ch)} if sc in (3, r) else o) for r, o in O.items()}, L))
    assert all(key(steps[-1][0][r]) == key(path[0][r]) for r in range(3))
    with mp.get_context("fork").Pool(13) as pl: need([(v, r, st[0][r], True) for st in steps for v in list(PRE) + list(TEST) for r in range(3)], pl)
    print("step by step: 2016 to 2020, then 2021 to 2024 (typical miss, mean log error)"); pre = day < CUT; last = None
    for n, st in zip(["start"] + [f"{x[0]} ({'city' if x[1] == 3 else AREAS[x[1]]})" for x in s["log"]], steps): x, z = errors(st, PRE), errors(st, TEST); print(f"  {n:58s} {g_(x[pre]):.1f}% {np.nanmean(np.abs(x[pre])):.4f}   {g_(z[~pre]):.1f}% {np.nanmean(np.abs(z[~pre])):.4f}" + (f"   p for this step in the test {wilcoxon(q_).pvalue:.2f}" if last is not None and len(q_ := (lambda d: d[np.abs(d) > 1e-12])(np.abs(last[~pre]) - np.abs(z[~pre]))) > 10 else "")); last = z
    a, b = errors(start, TEST), errors(path, TEST); t = day >= CUT; print("TEST 2021 to 2024   before -> after the rounds")
    for n, m in [("all", t)] + [(AREAS[r], t & (ar == r)) for r in range(3)] + [(str(v), (day >= D(v, 1, 1)) & (day < D(v + 1, 1, 1))) for v in TEST]: d, p = better(b, a, m); x = (np.abs(a[m]) - np.abs(b[m])); x = x[np.abs(x) > 1e-12]; print(f"  {n:15s} {g_(a[m]):.1f}% -> {g_(b[m]):.1f}%   mean log error gain {d:+.4f}, two sided p {wilcoxon(x).pvalue if len(x) > 10 else 1:.2f}   lean {100*np.expm1(np.median(a[m])):+.1f}% -> {100*np.expm1(np.median(b[m])):+.1f}%")

if __name__ == "__main__": main()
