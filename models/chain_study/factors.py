"""Factor study (2026-12-16). Which inputs of steps 1, 2 and 4 have earned their place? Rules written before any result was seen.

DATA      Sales closed 2003 to 2015 only. 2016 to 2024 is not opened until the list is frozen. Every year is valued by the two copies (3.5 and 10.5 years, or what there is since
          2003) from sales and permits known 90 days before that January. Judged years: 2007 to 2015 for step 1, 2008 to 2015 for steps 2 and 4 (they need scored sales first).
VERSION   The agreed one: equal weights on the picked 4 to 8 sales, one set of settings for the whole city, both copies.
PROOF     A factor stays with any ONE of these:
  obvious   on the short list written down here: location, sale date, buildable size, density, and for a past sale its price against fundamentals and its age
  research  a study, or an appraisal standard, that measured or requires this factor for land or property prices, in the same direction
  data      on unseen sales, in either of two tests:
              out   take it out of the full model and retrain: the error goes up
              in    add it to the obvious factors alone: the error goes down (this one is not fooled by overlapping factors)
            with p under 0.10 after a false discovery correction over all factors of the step, and the same direction in at least 2 of 3 periods: 2007 to 2009, 2010 to 2012, 2013 to 2015
ERROR     step 1: its own miss on unseen sales. step 2: how well it predicts a sale's miss as a guide. step 4: the miss of the final value. For steps 1 and 2 the final miss is reported too.
GROUPS    Overlapping factors are also tested together, and a group that passes keeps its members only if a member has its own proof or the group is one thing (classes, boroughs, profile).
HARM      A factor whose removal lowers the error by the same standard is flagged for the user, whatever its research says.
NEW       Factors we have data for but do not use are put through the same tests. They join with the same proof, research or data, unless the data test shows clear harm
          (the user's rule of 2026-12-16, set while the tests were still running. The first draft asked for the data proof)."""
import csv, json, pickle, sys, os, bisect
from datetime import date
from prune import *
import chain as CH
S2.SEEDS = 3; NEW_ = {**L, "area": np.inf}; OUT_ = K.CACHE / "err" / "factors"; OUT_.mkdir(exist_ok=True); Y1, Y2 = range(2007, 2016), range(2008, 2016); G = {}
# step 1, by column of the 63, then the candidates
ONE_ = {"latitude and longitude": (0, 1), "sale date": (2,), "buildable size": (3,), "land size": (4,), "frontage": (5,), "density (max FAR)": (6,), "bonus density": (7,), "built ratio": (8,), "value as a building": (9,), "city valuation": (10,), "lots in sale": (11,),
       "subway distance": (12,), "foot traffic": (13,), "commercial overlay": (14,), "special district": (15,), "homes on the lot": (16,), "year built": (17,), "neighborhood price level": (18,), "own last sale": (19, 20), "price trend": (21,), "building class": tuple(range(22, 31)), "borough": tuple(range(31, 35)), "lot profile": tuple(range(35, 63))}
GROUP1 = {"size: buildable, land, frontage": (3, 4, 5), "density and bonus": (6, 7), "transit and foot traffic": (12, 13), "overlay and special district": (14, 15), "what stands there: ratio, homes, year, class": (8, 16, 17, *range(22, 31)), "area price: neighborhood, borough, trend": (18, 21, *range(31, 35))}
CAND1 = {"split zoning lot": (63,), "land share of the city's value": (64,), "who owns it": (65, 66, 67), "zoning type (R, C, M)": (68, 69, 70), "10 year Treasury rate": (71,)}
OBV1 = (0, 1, 2, 3, 6)
# step 2, by column of V, then the block of 27 gaps, then the candidates
GROUP2 = {"price against anything: 5 comparisons": (0, 1, 2, 3, 4), "borough of the sale": (16, 17), "size, density, built ratio": (9, 10, 11), "27 differences from the lot": tuple(range(18, 45))}
CAND2 = {"split zoning lot (sale)": (45,), "who sold it": (46, 47), "zoning type (sale)": (48, 49), "special district or overlay (sale)": (50, 51)}; OBV2 = (0, 15)
# step 4: every gap with its log twin
T4 = {k: tuple([GAPS.index(k)] + ([len(GAPS) + CURVE.index(k)] if k in CURVE else [])) for k in GAPS}; GROUP4 = {"size, land, frontage gaps": tuple(c for k in ("size_gap", "land_gap", "front_gap") for c in T4[k]), "transit gaps": T4["subway_gap"] + T4["foot_gap"], "zoning gaps": T4["far_gap"] + T4["same_family"] + T4["same_zone"], "building gaps": T4["same_class"] + T4["both_open_land"] + T4["built_gap"] + T4["asis_gap"] + T4["comp_vacant"], "log versions of 5 gaps": tuple(range(len(GAPS), len(SIM)))}
NG = len(SIM); CAND4 = {"bonus density gap": (NG,), "special district or overlay differs": (NG + 1,), "split zoning differs": (NG + 2,), "different kind of owner": (NG + 3,), "year built gap": (NG + 4,)}; OBV4 = T4["dist_km"] + T4["years_before"] + T4["size_gap"]

def setup(first, end):
    Q, i, day, known, ar = sites(2010, end); TR = S2.trend_table([q["t"] for q in Q]); X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float)
    R = sorted((date.fromisoformat(a), float(b)) for f in ("dgs10_old.csv", "dgs10.csv") for a, b in list(csv.reader(open(K.CACHE / "err" / f)))[1:] if b not in ("", ".")); rd = [(a - K.D0).days for a, _ in R]; rate = lambda t: R[bisect.bisect_right(rd, t) - 1][1]
    with np.errstate(all="ignore"): ls = np.where(A["fmv"] > 0, A["fmv_land"] / np.maximum(np.maximum(A["fmv_land"], A["fmv"] * .45), 1), np.nan)
    z = lambda *k: np.isin(A["fam"], k).astype(float); ow = lambda *k: np.isin(A["owner"], k).astype(float)
    X = np.column_stack([X, A["split"][i], ls[i], ow("company")[i], ow("nonprofit", "public")[i], ow("person", "estate")[i], z("Residential")[i], z("Commercial")[i], z("Manufacturing")[i], [rate(q["t"]) for q in Q]])
    G.update(Q=Q, i=i, day=day, known=known, ar=ar, X=X, y=np.array([q["a"] for q in Q]), first=first, last=int(np.searchsorted([D(v, 1, 1) for v in range(1990, 2040)], end - 1, side="right") + 1989), VX=np.column_stack([A["split"], ow("company"), ow("nonprofit", "public", "estate"), z("Manufacturing"), z("Commercial"), A["special"], A["overlay"]]))
def step1(cols):
    """scores of every sale by its own year's model, per copy: [h of the 3.5 year copy, h of the 10.5 year copy]. cols: the inputs it may use. Kept on disk"""
    from catboost import CatBoostRegressor
    import hashlib
    cols = sorted(cols); f = OUT_ / f"s1_{G['last']}_{hashlib.md5(str(cols).encode()).hexdigest()[:12]}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    Z = G["X"][:, cols]; out = []
    for w in WINDOWS:
        CH.WINDOW = w; h = np.full(len(A["y"]), np.nan)
        for v in range(K.FROM + 2, G["last"] + 1):
            t = CH.learn(v, G["day"], G["known"]); b = (G["day"] >= D(v, 1, 1)) & (G["day"] < D(v + 1, 1, 1)); h[G["i"][b]] = np.mean([CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=1, allow_writing_files=False).fit(Z[t], G["y"][t]).predict(Z[b]) for k in range(3)], 0)
        out.append(h)
    pickle.dump(out, open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f); return out
def chain_(H, ys, cols2=None, cols4=None, ev=True, key=None):
    """final error of every sale, and (step 2) the squared error of the predicted noise on each sale's 30 closest. cols2, cols4: inputs steps 2 and 4 may use (None = as installed)"""
    n = len(G["Q"]); P_, noise = {}, np.full((2, n), np.nan); c2 = list(range(45)) if cols2 is None else sorted(cols2); c4 = set(range(NG) if cols4 is None else cols4)
    for c, w in enumerate(WINDOWS):
        F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); CH.WINDOW = w; VX = G["VX"][F["c"]]; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r], VX[r]])[:, c2]
        si, cc = G["i"][F["s"]], F["c"]; own = np.select([np.isin(A["owner"], ["company"]), np.isin(A["owner"], ["person", "estate"])], [1, 2], 0); EX = np.column_stack([np.abs(A["far_up"][si] - A["far_up"][cc]), (A["special"][si] != A["special"][cc]) | (A["overlay"][si] != A["overlay"][cc]), A["split"][si] != A["split"][cc], own[si] != own[cc], np.where((A["built"][si] > 0) & (A["built"][cc] > 0), np.abs(A["built"][si] - A["built"][cc]) / 50, np.where((A["built"][si] > 0) == (A["built"][cc] > 0), 0, 1))]).astype(float)
        X0 = F["X"]; X4 = np.hstack([X0, EX]); X4 = X4 * np.isin(np.arange(X4.shape[1]), list(c4))
        for v in ys:
            F["X"] = X0; T, N = (lambda o: (o[1], o[2]))((None, *[np.nonzero(m & (F["n"] >= 4))[0] for m in (CH.learn(v, F["day"], F["known"]) & (F["day"] >= D(K.FROM + 2, 1, 1)), (F["day"] >= D(v, 1, 1)) & (F["day"] < D(v + 1, 1, 1)))]))
            if ev:
                fv = OUT_ / f"ev_{G['last']}_{w}_{v}.pkl" if key else None                                  # the installed evidence step is shared by every test of step 4
                if fv and fv.exists(): T, N, q = pickle.load(open(fv, "rb"))
                else:
                    _, T, N, q, m = CH.validation(v, True)
                    if fv: pickle.dump((T, N, q), open(f"{fv}.{os.getpid()}", "wb")); os.replace(f"{fv}.{os.getpid()}", fv)
                r = rows(N); o = np.lexsort((X0[r, 0], F["s"][r])); r = r[o]; b = F["s"][r]; r = r[np.arange(len(r)) - np.searchsorted(b, b) < 30]; e = np.log(np.abs(F["a"][F["s"][r]] - F["y"][r] - F["D"][r, 0]) + .05); s = F["s"][r]; noise[c, N] = (np.bincount(s, (e - q[r]) ** 2, n) / np.maximum(np.bincount(s, minlength=n), 1))[N]
            cfg = {**NEW_, "val": ("pair",) if ev else ()}; q = {"pair": q} if ev else {}; F["X"] = X4; M = train(T, q, cfg)
            for a in N: P_.setdefault(a, []).append(scores_cfg(a, q, M))
        F["X"] = X0
    e = np.full(n, np.nan)
    for a, p in P_.items(): e[a] = price(a, p, True) - F["a"][a]
    return e, noise.mean(0)
def chain_s(*a, seeds=3, **k):
    """chain_ with step 2 trained on several random seeds: the size of each sale's miss, averaged. One seed alone can move the final miss by 0.1 to 0.4 points (seed_round.py)"""
    R = []
    for CH.SEED in range(1, seeds + 1): R.append(chain_(*a, **k))
    CH.SEED = 0; return np.mean([np.abs(e) for e, _ in R], 0), np.mean([z for _, z in R], 0)
BASE1 = set(range(63)); FULL2 = set(range(45)); FULL4 = set(range(NG))
def tasks():
    """name: (step, kind, factor, spec)"""
    t = {"full": ("", "", "", {})}
    for n, c in {**ONE_, **GROUP1}.items():
        t[f"1 out {n}"] = (1, "out", n, dict(c1=BASE1 - set(c)))
        if not set(c) <= set(OBV1): t[f"1 in {n}"] = (1, "in", n, dict(c1=set(OBV1) | set(c), only1=True))
    for n, c in CAND1.items(): t[f"1 out {n}"] = (1, "add", n, dict(c1=BASE1 | set(c))); t[f"1 in {n}"] = (1, "in", n, dict(c1=set(OBV1) | set(c), only1=True))
    t["1 base"] = (1, "base", "", dict(c1=set(OBV1), only1=True)); t["2 base"] = (2, "base", "", dict(c2=set(OBV2))); t["4 base"] = (4, "base", "", dict(c4=set(OBV4), ev=False))
    for n, c in {**{n: (k,) for k, n in enumerate(VN)}, **GROUP2}.items():
        t[f"2 out {n}"] = (2, "out", n, dict(c2=FULL2 - set(c)))
        if not set(c) <= set(OBV2): t[f"2 in {n}"] = (2, "in", n, dict(c2=set(OBV2) | set(c)))
    for n, c in CAND2.items(): t[f"2 out {n}"] = (2, "add", n, dict(c2=FULL2 | set(c))); t[f"2 in {n}"] = (2, "in", n, dict(c2=set(OBV2) | set(c)))
    for n, c in {**T4, **GROUP4}.items():
        t[f"4 out {n}"] = (4, "out", n, dict(c4=FULL4 - set(c)))
        if not set(c) <= set(OBV4): t[f"4 in {n}"] = (4, "in", n, dict(c4=set(OBV4) | set(c), ev=False))
    t["4 in evidence score"] = (4, "in", "evidence score", dict(c4=set(OBV4))); t["4 out evidence score"] = (4, "out", "evidence score", dict(ev=False))
    for n, c in CAND4.items(): t[f"4 out {n}"] = (4, "add", n, dict(c4=FULL4 | set(c))); t[f"4 in {n}"] = (4, "in", n, dict(c4=set(OBV4) | set(c), ev=False))
    return t
def do1(c): step1(c); return 1
def do(n):
    import hashlib
    f = OUT_ / f"t_{G['last']}_{hashlib.md5(n.encode()).hexdigest()[:12]}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    s = tasks()[n][3]; H = step1(s.get("c1", BASE1)); y = A["y"][G["i"]]; own = np.mean([h[G["i"]] for h in H], 0) - y; e, z = (np.full(len(y), np.nan),) * 2 if s.get("only1") else chain_(H, range(G["first"], G["last"] + 1), s.get("c2"), s.get("c4"), s.get("ev", True), key="c1" not in s and "c2" not in s); r = (n, own, e, z)
    pickle.dump(r, open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f); return r
def main():
    import time; t0 = time.time(); setup(2008, D(2016, 1, 1)); t = tasks(); print(len(G["Q"]), "sales 2003 to 2015,", len(t), "versions", f"{time.time()-t0:.0f}s", flush=True); ctx = mp.get_context("fork")
    if "quick" in sys.argv: t = {k: t[k] for k in ("full", "1 base", "4 base")}
    S_ = list({str(sorted(s[3].get("c1", BASE1))): s[3].get("c1", BASE1) for s in t.values()}.values())
    with ctx.Pool(14, maxtasksperchild=4) as p:
        for k, _ in enumerate(p.imap_unordered(do1, S_, chunksize=1), 1): k % 10 == 0 and print("step 1", k, "of", len(S_), f"{time.time()-t0:.0f}s", flush=True)
    R = {}
    with ctx.Pool(1) as p: p.map(do, ["full"])
    with ctx.Pool(6, maxtasksperchild=3) as p:
        for k, r in enumerate(p.imap_unordered(do, list(t), chunksize=1), 1): R[r[0]] = r[1:]; k % 10 == 0 and print("versions", k, "of", len(t), f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(dict(R=R, day=G["day"], ar=G["ar"], tasks=t), open(OUT_ / "dev.pkl", "wb")); f = R["full"]; d = G["day"]; m1, m2 = d >= D(2007, 1, 1), np.isfinite(f[1]); print("full: step 1 miss", round(100 * np.abs(f[0][m1]).mean(), 2), int(m1.sum()), "| final miss", round(100 * np.abs(f[1][m2]).mean(), 2), round(100 * float(np.median(np.abs(np.expm1(f[1][m2])))), 1), int(m2.sum()), "| noise", round(float(np.nanmean(f[2])), 3), f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__": main()
