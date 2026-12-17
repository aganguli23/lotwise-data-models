"""The combined model (2026-12-16): any mix of the choices settled in the study, trained from scratch and valued on one set of sales. Used to check that changes that help alone still help together.
A version is a dict: tag (which sales list), s1 (step 1 columns), s2 (step 2 columns), k (how many step 2 models are averaged), topics (step 4: {topic: gaps}), or topics None for separate gaps in s4, log.
Every version is judged on the same sales, the ones all lists share. Step 2 results are kept on disk by their exact inputs, so a version that shares them does not train them again."""
import hashlib
import factors as FA
from evidence_round import *
TOP = {"location": ("dist_km", "same_nta"), "sale date": ("years_before",), "size and shape": ("size_gap", "land_gap", "front_gap"), "density and zoning": ("far_gap", "same_family", "same_zone"), "transit and foot traffic": ("subway_gap", "foot_gap"),
       "what stands there": ("comp_vacant", "same_class", "both_open_land", "built_gap"), "price level around it": ("price_level_gap", "assess_gap"), "fundamentals": ("fundamentals_gap",), "kind of sale": ("lots_in_sale",)}
LOGS = ("dist_km", "years_before", "size_gap", "front_gap", "land_gap", "fundamentals_gap"); CD = OUT_ / "combo"; CD.mkdir(exist_ok=True); RAW1, RAW2 = 72, NV + 68
def rgrp(n):
    """which topic a raw fact belongs to"""
    for k, f in (("community districts and boroughs", n.startswith(("cd=", "council=", "boro="))), ("position and distance to business centers", n.startswith(("km_", "lat", "lon", "xcoord", "ycoord"))), ("subways and parks nearby", n.startswith("pt_")),
                 ("zoning labels", n.startswith(("zone=", "family=", "overlay=", "special=", "has_", "split", "n_zon", "transitzone", "limited_height"))), ("allowed density by use", "far" in n or n == "res_eq_rank"), ("lot size and shape", n.startswith(("lot_", "front", "irr", "lottype")) or n in ("log_lot_area", "easements"))):
        if f: return k
    return "flood zones and historic districts"
def h_(*a): return hashlib.md5(repr(a).encode()).hexdigest()[:14]
def prep(tag, first, end):
    global CAP
    CAP = None; G.pop("Q0", None); K.TAG = tag.split("~")[0]; FA.OUT_ = CD / f"s1{tag}"; FA.OUT_.mkdir(exist_ok=True); setup(first, end); G["odd"] = np.zeros(len(A["y"]), bool)
    if "~" in tag:                                                         # odd priced sales teach nothing and are never a comp, but their lots are still valued and judged
        import psycopg
        with psycopg.connect("dbname=lotwise") as cx: keep = {r[0] for r in cx.execute(f"SELECT sale_id FROM dev_sites{tag.split('~')[1]}")}
        G["odd"] = np.array([str(i) not in keep for i in A["id"]]); G["known"] = np.where(G["odd"][G["i"]], 10 ** 9, G["known"]); G["Q"] = [{**q, "c": q["c"][m], "X": q["X"][m], "y": q["y"][m]} for q in G["Q"] for m in [~G["odd"][q["c"]]]]
    wide(); Z = A["Z"].astype(float); G["X"] = np.hstack([G["X"], Z[G["i"]]]); G["VX"] = np.hstack([G["VX"], Z]); G["names"] = list(A["Zcols"])      # the raw facts behind the profile: step 1 columns from RAW1 on, step 2 columns from RAW2 on
CAP = None
def near_(q, cap):
    """only sales within cap km. A lot with fewer than 4 of them gets no value: a special site"""
    d = q["X"][:, 0]; m = d <= cap
    return {**q, "c": q["c"][m], "X": q["X"][m], "y": q["y"][m]}
def capped(cap):
    global CAP
    if "Q0" not in G: G["Q0"] = G["Q"]
    if cap != CAP: G["Q"] = G["Q0"] if cap is None else [near_(q, cap) for q in G["Q0"]]; CAP = cap
def frames(H, c):
    F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); CH.WINDOW = WINDOWS[c]
def evid(H, s1, s2, seed, ys, tag):
    out = {}
    for c in range(2):
        frames(H, c); VX = G["VX"][F["c"]]; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r], VX[r]])[:, sorted(s2)]
        for v in ys:
            f = CD / f"e_{h_(tag, CAP, sorted(s1), sorted(s2), seed, WINDOWS[c], v, G['last'])}.pkl"
            if f.exists(): out[c, v] = pickle.load(open(f, "rb")); continue
            CH.SEED = seed; _, T, N_, q, _ = CH.validation(v, True); out[c, v] = (T, N_, q.astype(np.float32)); pickle.dump(out[c, v], open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f)
    return out
def topics(tp, log, first):
    old = np.nonzero(F["day"][F["s"]] < D(first, 1, 1))[0]; out = []
    for t, ks in tp.items():
        M_ = [np.log(F["X"][:, GAPS.index(k)] + .1) if log and k in LOGS else F["X"][:, GAPS.index(k)] for k in ks]; out.append(np.mean([m / max(float(m[old].std()), 1e-9) for m in M_], 0))
    return np.column_stack(out)
def raw_gaps():
    """every raw fact as its own gap: numbers in standard deviations, labels 0 or 1"""
    si, c = G["i"][F["s"]], F["c"]; lab = np.array(["=" in x or x.startswith("has_") for x in G["names"]]); V_ = (A["Z"] * np.where(lab, A["zsd"], 1)).astype(np.float32); out = np.empty((len(si), V_.shape[1]), np.float32)
    for a in range(0, len(si), 200000): out[a:a + 200000] = np.abs(V_[si[a:a + 200000]] - V_[c[a:a + 200000]])
    return out
def A_KM(a, r): return F["X"][r, 0]
def value(V, ys, seeds=None):
    """{sale: error}, the learned shares and topic weights"""
    capped(V.get("cap")); s1, s2 = V["s1"], V["s2"]; H = step1(s1); sd = seeds or range(1, V.get("k", 5) + 1); E = [evid(H, s1, s2, s, ys, V["tag"]) for s in sd]; P_, info = {}, {}
    for c in range(2):
        frames(H, c); X0 = F["X"]; XX = topics(V["topics"], V.get("log", True), 2008) if V.get("topics") else X0[:, sorted(V["s4"])] if not V.get("raw4") else np.hstack([X0[:, sorted(V["s4"])], raw_gaps()])
        for v in ys:
            T, N_, _ = E[0][c, v]; q = np.mean([e[c, v][2].astype(float) for e in E], 0); F["X"] = XX; M = train(T, {"pair": q}, {**NEW_, "val": ("pair",)}); M["w"] = np.full_like(M["w"], M["w"][0].sum() / M["w"].shape[1]) if V.get("flat") else M["w"]; info[WINDOWS[c], v] = (float(M["adj"][0, 0] / M["ds"][0]), M["w"][0].tolist())
            for a in N_: P_.setdefault(a, []).append(scores_cfg(a, {"pair": q}, M))
        F["X"] = X0
    def far(a, p): o, _ = weigh(np.mean([x[0] for x in p], 0), None); r = F["st"][a] + o; return float(A_KM(a, r).mean())
    return {str(A["id"][G["i"][a]]): (price(a, p, True) - F["a"][a], int(F["day"][a]), int(F["ar"][a]), far(a, p)) for a, p in P_.items()}, info
def fit1(j):
    from catboost import CatBoostRegressor
    cols, w, v = j; CH.WINDOW = w; t = CH.learn(v, G["day"], G["known"]); b = (G["day"] >= D(v, 1, 1)) & (G["day"] < D(v + 1, 1, 1)); Z = G["X"][:, cols]
    return w, v, np.mean([CatBoostRegressor(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, random_seed=k, verbose=0, thread_count=1, allow_writing_files=False).fit(Z[t], G["y"][t]).predict(Z[b]) for k in range(3)], 0)
def fast1(s1):
    """step1() with the years side by side, kept in the same file"""
    cols = sorted(s1); f = FA.OUT_ / f"s1_{G['last']}_{hashlib.md5(str(cols).encode()).hexdigest()[:12]}.pkl"
    if f.exists(): return
    H = {w: np.full(len(A["y"]), np.nan) for w in WINDOWS}
    with mp.get_context("fork").Pool(14) as p:
        for w, v, x in p.imap_unordered(fit1, [(cols, w, v) for w in (10.5, 3.5) for v in range(G["last"], K.FROM + 1, -1)], chunksize=1): H[w][G["i"][(G["day"] >= D(v, 1, 1)) & (G["day"] < D(v + 1, 1, 1))]] = x
    pickle.dump([H[w] for w in WINDOWS], open(f, "wb"))
def _ev(j):
    V, seed, c, v = j; s2 = V["s2"]; f = CD / f"e_{h_(V['tag'], V.get('cap'), sorted(V['s1']), sorted(s2), seed, WINDOWS[c], v, G['last'])}.pkl"
    if f.exists(): return
    capped(V.get("cap")); frames(step1(V["s1"]), c); VX = G["VX"][F["c"]]; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r], VX[r]])[:, sorted(s2)]; CH.SEED = seed; _, T, N_, q, _ = CH.validation(v, True); pickle.dump((T, N_, q.astype(np.float32)), open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f)
def _val(j): n, V, ys, seeds = j; return n, *value(V, ys, seeds)
def many_(VS, first, end, groups=1):
    """every version, trained and valued. groups: how many separate sets of step 2 seeds, to average luck out"""
    ys = range(first, int(np.searchsorted([D(v, 1, 1) for v in range(1990, 2040)], end - 1, side="right") + 1990)); out = {}
    for tag in dict.fromkeys(V["tag"] for V in VS.values()):
        prep(tag, first, end); my = {n: V for n, V in VS.items() if V["tag"] == tag}; s1s = list({str(sorted(V["s1"])): V["s1"] for V in my.values()}.values())
        for x in s1s: fast1(x)
        jobs, seen_ = [], set()
        for V in my.values():
            for s in range(1, V.get("k", 5) * groups + 1):
                key = (V.get("cap"), str(sorted(V["s1"])), str(sorted(V["s2"])), s)
                if key not in seen_: seen_.add(key); jobs += [(V, s, c, v) for v in reversed(ys) for c in (1, 0)]
        with mp.get_context("fork").Pool(6, maxtasksperchild=12) as p: p.map(_ev, jobs, chunksize=1)
        with mp.get_context("fork").Pool(8, maxtasksperchild=1) as p:
            for n, e, info in p.imap_unordered(_val, [((n, g), V, ys, range(g * V.get("k", 5) + 1, (g + 1) * V.get("k", 5) + 1)) for n, V in my.items() for g in range(groups)], chunksize=1): out[n] = (e, info)
    return out
def compare(out, names, base, groups=1, only=None, show=True):
    ids = sorted(set.intersection(*[set(out[n, g][0]) for n in names for g in range(groups)]) & (only or set(out[base, 0][0]))); m = {n: np.mean([[abs(out[n, g][0][i][0]) for i in ids] for g in range(groups)], 0) for n in names}; sg = {n: np.array([out[n, 0][0][i][0] for i in ids]) for n in names}; R = {}
    for n in names:
        x = m[n] - m[base]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; R[n] = dict(n=len(ids), log=100 * float(m[n].mean()), typical=100 * float(np.median(np.abs(np.expm1(sg[n])))), change=100 * float(x.mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), p=float(wilcoxon(z).pvalue) if len(z) else 1.)
        show and print(f"{n:44s} n {len(ids)} typical {R[n]['typical']:.1f}% log {R[n]['log']:.2f} change {R[n]['change']:+.2f} [{R[n]['lo']:+.2f}, {R[n]['hi']:+.2f}] p {R[n]['p']:.3f}", flush=True)
    return R
