"""How should step 4 compare two lots' profiles? (the user's question, 2026-12-16.) Today one number, the profile gap, adds up the squared differences of the first 40 blends, so topics with many facts (zoning labels,
districts) speak louder inside it, and rare labels make lots look far apart. 2003 to 2015 sales, judged on 2008 to 2015, without value as a building. Only step 4 changes. Written before any result was seen.
  today     one profile gap
  hybrid    one gap per topic (position, nearby places, density, size and shape, zoning labels, districts, flood and other), each with its own learned weight. Numbers: average standardized difference.
            Labels: how many differ, so a rare label counts like any other
  none      no profile gap at all: distance, neighborhood, zoning, density and size have their own gaps already
  all 246   every fact is its own gap with its own weight
  one voice every topic of step 4 speaks once, the profile's topics folded in (the user's choice, 2026-12-16): 10 topics and the evidence score. A topic is the plain average of its members, each scaled to its usual
            size first (measured on pairs before the judged years). "one voice, log" is the same with distance, date, size and fundamentals on a log scale, where the first step counts most
USER RULE One voice is used unless it makes values significantly worse than today: added miss above 0 with p under 0.05. If both shapes pass, the one with the lower miss. If neither does, stop and report.
OLD RULE  (for the versions below, kept for reference) The fairest readable version is the hybrid. It replaces today's when it is proven no worse: the top of the 95% range of the added miss stays under 0.25 points. If none passes that too and ties the hybrid,
          the shorter one wins. Anything else replaces today's only by beating it with p under 0.05. Saves err/factors/gaps.json"""
from profile_round import *
PG = T4["profile_gap"]; AS = T4["asis_gap"]
def extra(kind):
    si, c = G["i"][F["s"]], F["c"]; Z, cols = A["Z"].astype(np.float32), A["Zcols"]; lab = np.array(["=" in x or x.startswith("has_") for x in cols])
    sd = np.where(lab, A["zsd"], 1).astype(np.float32); V = Z * sd                                  # labels back to 0 and 1
    if kind == "all 246": out = np.empty((len(si), len(cols)), np.float32)
    else: g = np.array([grp(x) for x in cols]); tp = sorted(set(g)); out = np.empty((len(si), len(tp)), np.float32)
    for a in range(0, len(si), 200000):
        d = np.abs(V[si[a:a + 200000]] - V[c[a:a + 200000]])
        if kind == "all 246": out[a:a + 200000] = d
        else:
            for k, t in enumerate(tp): m = g == t; L_ = lab[m]; q = d[:, m]; out[a:a + 200000, k] = (q[:, ~L_].mean(1) if (~L_).any() else 0) + q[:, L_].sum(1) / 2
    return out
VOICE = {"location": (("dist_km", "same_nta"), ("position", "district")), "sale date": (("years_before",), ()), "size and shape": (("size_gap", "land_gap", "front_gap"), ("size",)), "density and zoning": (("far_gap", "same_family", "same_zone"), ("density", "zoning")), "transit and foot traffic": (("subway_gap", "foot_gap"), ("near",)),
         "what stands there": (("comp_vacant", "same_class", "both_open_land", "built_gap"), ()), "price level around it": (("price_level_gap", "assess_gap"), ()), "fundamentals": (("fundamentals_gap",), ()), "kind of sale": (("permit_lag", "lots_in_sale"), ()), "flood, historic and other": ((), ("other",))}
LOGGED = {"dist_km", "years_before", "size_gap", "front_gap", "land_gap", "fundamentals_gap"}
def voices(log):
    """one number per topic for every pair: the average of its members, each divided by its usual spread"""
    P_ = extra("hybrid"); tp = sorted({grp(x) for x in A["Zcols"]}); old = np.nonzero(F["day"][F["s"]] < D(G["first"], 1, 1))[0]; out = []
    for t, (mine, prof) in VOICE.items():
        M_ = [np.log(F["X"][:, GAPS.index(k)] + .1) if log and k in LOGGED else F["X"][:, GAPS.index(k)] for k in mine] + [P_[:, tp.index(k)] for k in prof]; out.append(np.mean([m / max(float(m[old].std()), 1e-9) for m in M_], 0))
    return np.column_stack(out)
def chain4(H, ys, kind, raw2=None, tag=""):
    n = len(G["Q"]); P_, w_ = {}, {}
    for c, w in enumerate(WINDOWS):
        F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); CH.WINDOW = w; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r]])[:, [k for k in range(45) if k not in (3, 18 + AS[0])]]; X0 = F["X"]
        if raw2 is not None: CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r], raw2[F["c"][r]]])[:, [k for k in range(45 + raw2.shape[1]) if k not in (3, 18 + AS[0])]]
        keep = [k for k in range(NG) if k not in AS and (kind == "today" or k not in PG)]; EX = extra(kind) if kind in ("hybrid", "all 246") else None; VO = voices("log" in kind) if kind.startswith("one voice") else None
        for v in ys:
            F["X"] = X0; f = OUT_ / f"g4{tag}_{w}_{v}.pkl"
            if f.exists(): T, N, q = pickle.load(open(f, "rb"))
            else: _, T, N, q, _ = CH.validation(v, True); pickle.dump((T, N, q), open(f, "wb"))
            F["X"] = VO if VO is not None else X0[:, keep] if EX is None else np.hstack([X0[:, keep], EX]); M = train(T, {"pair": q}, {**NEW_, "val": ("pair",)}); w_[w, v] = M["w"][0]
            for a in N: P_.setdefault(a, []).append(scores_cfg(a, {"pair": q}, M))
        F["X"] = X0
    e = np.full(n, np.nan)
    for a, p in P_.items(): e[a] = price(a, p, True) - F["a"][a]
    return e, w_, keep
def warm(j):
    """the evidence step of one copy and one year, kept on disk for every version"""
    c, v = j; w = WINDOWS[c]; f = OUT_ / f"g4_{w}_{v}.pkl"; H = W["gap"]
    if f.exists(): return
    F.clear(); F.update(day=G["day"], known=G["known"], ar=G["ar"], i=G["i"], h=H[c]); F.update(flat(G["Q"], G["i"], H[c])); CH.WINDOW = w; CH.seen = lambda r, pair: np.hstack([F["V"][r], F["X"][r]])[:, [k for k in range(45) if k not in (3, 18 + AS[0])]]; _, T, N, q, _ = CH.validation(v, True); pickle.dump((T, N, q), open(f, "wb"))
def gjob(k): return k, chain4(W["gap"], range(2008, 2016), k)
def main():
    FA.OUT_ = OUT_; setup(2008, D(2016, 1, 1)); H = step1(BASE1 - {9}); E, R = {}, {}; tp = sorted({grp(x) for x in A["Zcols"]}); print(len(G["Q"]), "sales,", sum(len(q["c"]) for q in G["Q"]), "pairs, topics", tp, flush=True)
    W["gap"] = H; ks = ("today", "one voice", "one voice, log", "hybrid", "none", "all 246")
    with mp.get_context("fork").Pool(5) as p: p.map(warm, [(c, v) for c in (1, 0) for v in range(2015, 2007, -1)], chunksize=1)
    with mp.get_context("fork").Pool(6, maxtasksperchild=1) as p: Z_ = dict(p.imap_unordered(gjob, ks, chunksize=1))
    for k in ks:
        E[k], w_, keep = Z_[k]; a, b = np.abs(E[k]), np.abs(E["today"]); t = np.isfinite(a) & np.isfinite(b); x = (a - b)[t]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; R[k] = [100 * float(a[t].mean()), 100 * float(x.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(z).pvalue) if len(z) else 1., 100 * float(np.median(np.expm1(a[t])))]
        W_ = np.array(list(w_.values())); print(f"{k:8s} log {R[k][0]:.2f} change {R[k][1]:+.2f} [{R[k][2]:+.2f}, {R[k][3]:+.2f}] p {R[k][4]:.3f} typical {R[k][5]:.1f}%  inputs with weight {np.mean((W_ > 1e-6).sum(1)):.0f} of {W_.shape[1]}", {t_: round(float((W_[:, len(keep) + j] / W_.sum(1)).mean()), 3) for j, t_ in enumerate(tp)} if k == "hybrid" else dict(zip([*VOICE, "evidence"], np.round((W_ / W_.sum(1, keepdims=True)).mean(0), 3).tolist())) if k.startswith("one") else "", flush=True)
    json.dump(R, open(OUT_ / "gaps.json", "w"), indent=1)
if __name__ == "__main__": main()
