"""How much each number choice matters (2026-12-16): one number changed at a time, everything after it retrained, valued on the full rolling test (2016 to 2024). Nothing is chosen here.
p: paired Wilcoxon against the installed setting. Saves .cache/err/sensitivity.json as it goes"""
import inspect, json, re
from design import *
import chain as CH
OUT = {}; FILE = K.CACHE / "err" / "sensitivity.json"
def pick(s, least=4, most=8, worth=.1):
    o = np.argsort(-s, kind="stable")[:most]; w = np.exp(s[o] - s[o[0]]); k = max(least, int((w >= worth).sum())); o, w = o[:k], w[:k]; return o, w / w.sum()
def value2(C, ys, M=None, pi=(.5, .5), km=99., yrs=99., **kw):
    n = len(C[0][2]["n"]); e = np.full(n, np.nan); P = {}
    for c, (_, _, f, VQ, M0) in enumerate(C):
        F.clear(); F.update(f)
        for v in ys:
            for a in VQ[v][1]: P.setdefault((v, a), []).append(scores_cfg(a, VQ[v][2], (M[c] if M else M0)[v]))
    for (v, a), p in P.items():
        st = F["st"][a]; r = np.arange(st, st + F["n"][a]); s, ad = (sum(w * x[j] for w, x in zip(pi, p)) / sum(pi) for j in range(2)); X = F["X"][r]; m = (X[:, 0] <= km) & (X[:, 1] <= yrs)
        if m.sum() >= 4: s = np.where(m, s, s.min() - 60)
        o, w = pick(s, **kw); e[a] = float(w @ (F["y"][r[o]] + ad[o])) - F["a"][a]
    return e
def patched(fn, *subs):
    src = inspect.getsource(fn)
    for a, b in subs: assert src.count(a) == 1, (a, src.count(a)); src = src.replace(a, b)
    g = dict(CH.__dict__); exec(src, g); return g[fn.__name__]
def build_pair(ys, w):
    CH.WINDOW = w; R = Parallel(5, prefer="threads")(delayed(CH.validation)(v, True) for v in ys); return {v: (T, N, {"pair": q}, {"pair": m}) for v, T, N, q, m in R}
def main():
    ys = range(2016, 2025); C = copies(ys); d = C[0][2]["day"]; t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)); ape = lambda e: 100 * float(np.median(np.abs(np.expm1(e[t]))))
    def say(group, name, e, b):
        name = str(name)
        x = np.abs(e[t]) - np.abs(b[t]); z = x[np.isfinite(x) & (np.abs(x) > 1e-12)]; OUT.setdefault(group, []).append([name, round(ape(e), 2), round(100 * float(np.nanmean(x)), 3), float(wilcoxon(z).pvalue) if len(z) > 10 else 1.]); r = OUT[group][-1]; json.dump(OUT, open(FILE, "w"), indent=1); print(f"{group:34s} {name:22s} {r[1]:.1f}%  change {r[2]:+.2f}  p {r[3]:.3f}", flush=True)
    base = value2(C, ys); OUT["installed"] = [["installed", round(ape(base), 2), 0, 1]]; print("installed", round(ape(base), 2), flush=True)
    for x in (3, 5, 6): say("fewest comps (4)", x, value2(C, ys, least=x), base)
    for x in (5, 6, 12, 20): say("most comps (8)", x, value2(C, ys, most=x), base)
    for x in (.02, .05, .2, .4): say("cut at share of best weight (10%)", x, value2(C, ys, worth=x), base)
    for x in (2., 3., 4.): say("farthest comp, km (5)", x, value2(C, ys, km=x), base)
    for x in (1.5, 2., 3., 4.): say("oldest comp, years (5)", x, value2(C, ys, yrs=x), base)
    for x in ((1, 0), (.75, .25), (.25, .75), (0, 1)): say("weight of the short copy (50%)", x[0], value2(C, ys, pi=x), base)
    def retrain(fn):
        out = []
        for _, _, f, VQ, _ in C: F.clear(); F.update(f); out.append(dict(zip(ys, Parallel(6)(delayed(_fit)(fn, {k: f[k] for k in f}, VQ[v][0], VQ[v][2]["pair"]) for v in ys))))
        return out
    for x in (1e-3, 3e-3, 3e-2, .1): say("ridge on weights (0.01)", x, value2(C, ys, retrain(("cfg", "l2", x))), base)
    for x in (3e-3, 1e-2, .1, 1.): say("pull of areas to city (0.03)", x, value2(C, ys, retrain(("cfg", "area", x))), base)
    for x in (.15, .3, 1.2, 9.): say("Huber turning point (0.6)", x, value2(C, ys, retrain(("sub", "h = .6", f"h = {x}"))), base)
    for x in (.001, .02, .05): say("adjustment clip, tail (0.5%)", x, value2(C, ys, retrain(("sub", ".005, 0), np.quantile(Dd, .995", f"{x}, 0), np.quantile(Dd, {1 - x}"))), base)
    nf = CH.noise_fit
    for g, vals, sub in (("step 2 trees (250)", (80, 600), "iterations=250"), ("step 2 depth (4)", (2, 6), "depth=4"), ("step 2 learning rate (0.05)", (.02, .12), "learning_rate=.05"), ("step 2 leaf ridge (30)", (3, 100), "l2_leaf_reg=30"), ("step 2 comps per site (30)", (10, 80), "k=30"), ("step 2 error floor (0.05)", (.01, .2), "+ .05)")):
        for x in vals:
            CH.noise_fit = patched(nf, (sub, f"+ {x})" if sub.startswith("+") else sub.split("=")[0] + f"={x}")); C2 = []
            for w, R, f, VQ, _ in C: F.clear(); F.update(f); Q2 = build_pair(ys, w); C2.append((w, R, f, Q2, {v: train(Q2[v][0], Q2[v][2], L) for v in ys}))
            say(g, x, value2(C2, ys), base); CH.noise_fit = nf
    from catboost import CatBoostRegressor
    Q, i, day, known, ar = sites(2010, 10 ** 9)
    def step1(**o):
        class D3(S2.Trees):
            def fit(s, X, y): p = dict(loss_function="MAE", iterations=600, depth=5, learning_rate=.05, l2_leaf_reg=10, verbose=0, thread_count=3) | o; s.ms = [CatBoostRegressor(**p, random_seed=k).fit(X, y) for k in range(3)]; return s
        old = LEARN["CatBoost"]; LEARN["CatBoost"] = D3; out = []
        for w in WINDOWS:
            CH.WINDOW = w; h, m, X = CH.fundamentals(Q, i, day, known); F.clear(); F.update(day=day, known=known, ar=ar, i=i, h=h); F.update(flat(Q, i, h)); Q2 = build_pair(ys, w); out.append((w, {"i": i}, dict(F), Q2, {v: train(Q2[v][0], Q2[v][2], L) for v in ys}))
        LEARN["CatBoost"] = old; return value2(out, ys)
    b3 = step1(); say("step 1 seeds (3)", "3 again (check)", b3, base)
    for k, vals, n in (("iterations", (200, 1500), "step 1 trees (600)"), ("depth", (3, 7), "step 1 depth (5)"), ("learning_rate", (.02, .1), "step 1 learning rate (0.05)"), ("l2_leaf_reg", (2, 40), "step 1 leaf ridge (10)"), ("loss_function", ("RMSE",), "step 1 loss (absolute error)")):
        for x in vals: say(n, x, step1(**{k: x}), b3)
def _fit(fn, f, T, q):
    F.clear(); F.update(f); tr = CH.train if fn[0] == "cfg" else patched(CH.train, (fn[1], fn[2])); CH.F.update(f); return tr(T, {"pair": q}, {**L, fn[1]: fn[2]} if fn[0] == "cfg" else L)
if __name__ == "__main__": main()
