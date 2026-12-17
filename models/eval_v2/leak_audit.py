"""Look-ahead audit of the App V2 comp picker (2026-12-14). Rebuilds the held-out test from raw sales, checks the date of every comp used,
then retrains and retests with each possible source of future information removed. Read only: never touches the live model.
Run from lotwise/final/api: PYTHONPATH=.:../models ../models/.venv/bin/python ../models/eval_v2/leak_audit.py"""
import inspect, json, multiprocessing as mp, sys
from datetime import date
from pathlib import Path
import numpy as np
import fast_calibrate as FC
from lotwise.engines import comps as C, params
from lotwise.engines.ranker import BASELINE_WEIGHTS
from scipy.stats import wilcoxon

H = Path(__file__).parent
D = lambda y, m, d: (date(y, m, d) - date(2000, 1, 1)).days
CUT, TRAIN_END = D(2024, 12, 13), D(2024, 11, 22)
V1 = json.load(open(H / "v1_preds.json"))["preds"]
W = np.array([BASELINE_WEIGHTS.get(k, 0.0) for k in C.FEATURES])
F = {k: i for i, k in enumerate(C.FEATURES)}
PCF = [i for k, i in F.items() if k.startswith("pc")]
OPT = {}
# the app's own comp rules and inputs, stopped just before scoring
src = inspect.getsource(FC.fee_base).split("    sc = scorer(X)")[0].replace("def fee_base", "def feats").replace('(A["day"] < as_of)', '(A["day"] < as_of - OPT["lag"])')
src += "    return cand, X, window > float(cfg['window_years'])\n"
assert 'OPT["lag"]' in src
ns = dict(vars(FC)); ns["OPT"] = OPT; exec(src, ns); feats = ns["feats"]

def load(outliers):
    A0 = FC.db.all
    if outliers == "pre":      # outlier limits from sales before the test period only, and keep every usable sale in the test
        orig = FC.load; s = inspect.getsource(orig).replace('and not r["ppbsf_outlier"] ', ''); n2 = dict(vars(FC)); exec(s, n2); A = n2["load"]()
        bad = np.zeros(len(A["day"]), bool)
        for b in set(A["boro"]):
            m = A["boro"] == b; x = A["ppbsf"][m & (A["day"] < CUT)]; bad |= m & (np.abs(A["ppbsf"] - x.mean()) > 3 * x.std())
        A["bad"] = bad
    else:
        A = FC.load(); A["bad"] = np.zeros(len(A["day"]), bool)
    return A

def levels(A, d, clean):
    if not clean: return FC.nta_levels_for(A, d)
    ok = (A["permit_day"] < d) & (A["day"] < d - OPT["lag"]) & ~A["bad"]
    return FC.nta_levels_for({k: A[k][ok] for k in ("day", "nta", "ppbsf")}, d)

def one(i):
    r = feats(i)
    if r is None: return None
    A = FC.G["A"]; c, X, wide = r
    return i, c, X.astype(np.float32), wide

def build(outliers="all", clean_levels=False, lag=0):
    OPT.update(lag=lag); A = load(outliers)
    FC._init(A, params.setting("comp_rules"), {}, None)
    if outliers == "pre":      # out of range sales cannot be comps, but stay as test subjects
        A["permit_day"] = np.where(A["bad"], 10 ** 9, A["permit_day"])
    pick = [i for i, r in enumerate(A["rows"]) if r["sale_year"] >= 2018 and r["nta_code"] and r["first_permit_date"]]
    days = sorted({int(A["day"][i]) for i in pick})
    for d in days: FC.G["levels"][d] = levels(A, d, clean_levels)
    with mp.get_context("fork").Pool(12) as p: q = [x for x in p.map(one, pick, chunksize=40) if x]
    q.sort(key=lambda t: (A["day"][t[0]], t[0]))
    return A, q

def label(e): return np.select([e < .1, e < .2, e < .35, e < .6], [4, 3, 2, 1], 0)

def fit(A, q, cols, end=TRAIN_END, strict=False, stop=None):
    from catboost import CatBoostRanker, Pool
    tr = [t for t in q if A["day"][t[0]] < end and not t[3] and not A["bad"][t[0]]]
    if strict:                 # training sales must already have had their permit by the end of training
        pd_ = np.array([FC_day(A, t[0]) for t in tr]); tr = [t for t, x in zip(tr, pd_) if x < end]
    v = int(len(tr) * .85)
    def pool(qs):
        X = np.concatenate([t[2] for t in qs]); y = np.concatenate([label(np.abs(np.log(np.maximum(A["ppbsf"][t[1]], 1) / A["ppbsf"][t[0]]))) for t in qs])
        return Pool(X[:, cols], y, group_id=np.repeat(np.arange(len(qs)), [len(t[1]) for t in qs]), baseline=X @ W)
    m = CatBoostRanker(loss_function="YetiRank", iterations=800, depth=5, l2_leaf_reg=10, learning_rate=.05, random_seed=7, verbose=0, od_type="Iter", od_wait=80, thread_count=12)
    m.fit(pool(tr[:v]), eval_set=pool(tr[v:]), use_best_model=True)
    return (lambda X: X @ W + m.predict(X[:, cols])), len(tr), m.get_best_iteration()

def FC_day(A, i): return (A["rows"][i]["first_permit_date"] - date(2000, 1, 1)).days

def predict(A, q, scorer, lo=CUT, hi=10 ** 9):
    out, used = {}, []
    ts = [t for t in q if lo <= A["day"][t[0]] < hi]
    for i, c, X, _ in ts:
        s = scorer(X); o = np.argsort(-s, kind="stable")[:5]; w = np.exp((s[o] - s[o].max()) / .6); w /= w.sum()
        out[str(A["sale_id"][i])] = (float(np.exp((w * np.log(np.maximum(A["ppbsf"][c[o]], 1))).sum())), float(A["ppbsf"][i])); used.append((i, c[o]))
    return out, used

def rand(A, q, draws=20):
    e = {}
    for d in range(draws):
        rg = np.random.default_rng(100 + d); p, _ = predict(A, q, lambda X: rg.random(len(X)))
        for k, (a, b) in p.items(): e.setdefault(k, []).append(abs(np.log(a / b)))
    return {k: np.mean(v) for k, v in e.items()}

err = lambda p, ids: np.array([abs(np.log(p[i][0] / p[i][1])) for i in ids])
pct = lambda e: 100 * np.expm1(np.median(e))
ALL = list(range(len(C.FEATURES))); PAIRS = [i for i in ALL if i not in PCF]

def main():
    P = {}
    A, q = build(); live, name = FC.make_scorer(); P["0 live model, as reported"], used = predict(A, q, live)
    ids = sorted(set(V1) & set(P["0 live model, as reported"])); print(name, len(ids), "sales")
    saved = {p["sale_id"]: p["pred"] for p in json.load(open(H / "f_live.json"))["preds"]}
    print("largest gap to the saved predictions:", max(abs(saved[i] / P["0 live model, as reported"][i][0] - 1) for i in ids))
    late = perm = own = n = 0; gap = []
    for i, c in used:
        n += len(c); late += (A["day"][c] >= A["day"][i]).sum(); perm += (np.array([FC_day(A, j) for j in c]) >= A["day"][i]).sum(); own += (A["bbl"][c] == A["bbl"][i]).sum(); gap += list(A["day"][i] - A["day"][c])
    print(f"comps used {n}: sold on/after the valuation date {late}, permit filed on/after it {perm}, same lot {own}, closest sale {min(gap)} days before, within 30 days {np.mean(np.array(gap) < 30):.1%}")
    R = {"0": rand(A, q)}
    P["1 hand set score only"], _ = predict(A, q, lambda X: X @ W)
    def run(nm, A, q, cols, **k):
        s, nt, it = fit(A, q, cols, **k); P[nm], _ = predict(A, q, s); print(nm, "train", nt, "trees", it, flush=True)
    run("2 retrained, all 58 inputs", A, q, ALL); run("3 no lot profile inputs", A, q, PAIRS)
    # choosing the design without the test set: train to mid 2023, compare on mid 2023 to Nov 2024
    s, *_ = fit(A, q, ALL, end=D(2023, 7, 1)); a, _ = predict(A, q, s, D(2023, 7, 1), TRAIN_END); b, _ = predict(A, q, lambda X: X @ W, D(2023, 7, 1), TRAIN_END)
    k = sorted(a); ea, eb = err(a, k), err(b, k); print(f"choice on pre-test years, {len(k)} sales: corrected {pct(ea):.1f} hand {pct(eb):.1f} p {wilcoxon(ea, eb).pvalue:.2g}")
    A, q = build(clean_levels=True); run("4 no lot profile, price levels strict", A, q, PAIRS, strict=True)
    A, q = build("pre", True); run("5 plus outlier limits from before the test", A, q, PAIRS, strict=True); R["5"] = rand(A, q); full5 = (A, q)
    extra = [x for x in P["5 plus outlier limits from before the test"]]
    for L in (60, 90, 180):
        A, q = build("pre", True, L); run(f"6 plus {L} day recording delay", A, q, PAIRS, strict=True); R[str(L)] = rand(A, q)
        P[f"7 hand only, {L} day delay"], _ = predict(A, q, lambda X: X @ W)
    common = sorted(set.intersection(set(ids), *[set(p) for p in P.values()])); print("common sales", len(common))
    ev1 = np.array([abs(np.log(V1[i]["pred"] / V1[i]["actual"])) for i in common]); bor = np.array([i.split("-")[2] for i in common]); mb = np.isin(bor, ["1", "3"])
    print(f"{'V1 as reported':48s} all {pct(ev1):.1f}  MN+BK {pct(ev1[mb]):.1f}")
    for nm, p in P.items():
        e = err(p, common); lr = np.array([np.log(p[i][0] / p[i][1]) for i in common])
        print(f"{nm:48s} all {pct(e):.1f}  MN+BK {pct(e[mb]):.1f}  lean {100*np.expm1(np.median(lr)):+.1f} / {100*np.expm1(np.median(lr[mb])):+.1f}  p vs V1 {wilcoxon(e, ev1).pvalue:.2g}")
    for nm, r in R.items():
        e = np.array([r[i] for i in common if i in r]); print("random", nm, f"{pct(e):.1f}")
    p5 = P["5 plus outlier limits from before the test"]; print("every usable test sale incl. price outliers", len(p5), f"{pct(err(p5, list(p5))):.1f}", "random", f"{pct(np.array(list(R['5'].values()))):.1f}")
    json.dump({k: v for k, v in P.items()}, open(sys.argv[1], "w"))

if __name__ == "__main__": main()
