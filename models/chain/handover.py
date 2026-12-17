"""Two questions (2026-12-14). (1) Does learning from 2003 on (LOTWISE_FROM=2003) instead of 2010 cost accuracy, and how far back can the value history go? (2) Each January's retrain
makes values jump. Phase it in: on day d of year y a site is scored by last January's model with weight 1 - d/365 and this January's with d/365, the scores averaged before comps are
picked (4 copies instead of 2). No model ever sees a later sale. Saves errors by sale to .cache/err/handover{tag}.pkl"""
from blend import *
def main():
    first = 2012 if K.FROM < 2010 else 2014; ys = range(first, NOW + 1); C = copies(ys); n = len(C[0][2]["n"]); day = C[0][2]["day"]; yr = np.searchsorted([D(v, 1, 1) for v in range(2001, 2029)], day, side="right") + 2000; S = [{}, {}]
    for _, R, f, VQ, Ms in C:
        F.clear(); F.update(f)
        for v in ys:
            for a in VQ[v][1]: S[0].setdefault(a, []).append(scores_(a, VQ[v][2], Ms[v]))
        hs = R["h"][R["i"]].copy()                                         # the same sites scored by the model of the January before
        for v in ys[1:]: k = VQ[v][1]; hs[k] = R["by_year"][v - 1].predict(R["X"][k])
        F.update(flat(R["Q"], R["i"], R["h"], hs))
        for v in ys[1:]:
            r = rows(VQ[v][1]); q = np.full(len(F["s"]), np.nan); q[r] = VQ[v - 1][3]["pair"].predict(seen(r, True))
            for a in VQ[v][1]: S[1].setdefault(a, []).append(scores_(a, {"pair": q}, Ms[v - 1]))
    out = np.full((n, 7), np.nan)                                          # actual, new model, old model, phased in, share of the new one, phased in as of the valuation day (90 days before, same year only), the same with a switch of 4 months, November to February
    for a, new in S[0].items():
        o = S[1].get(a); w = (day[a] - D(int(yr[a]), 1, 1)) / 365.25; v1 = one(a, new)[0]; out[a, :2] = F["a"][a], v1
        if o:
            mix = [tuple(2 * k * x for x in p) for k, ps in ((w, new), (1 - w, o)) for p in ps]; s, ad, _ = (np.mean([p[j] for p in mix], 0) for j in range(3)); i, ww = weigh(s, None); y = F["y"][F["st"][a]:F["st"][a] + F["n"][a]]; out[a, 2:5] = one(a, o)[0], float(ww @ (y[i] + ad[i])), w; u = w - LEAD / 365.25
            if u >= 0: mix = [tuple(2 * k * x for x in p) for k, ps in ((u, new), (1 - u, o)) for p in ps]; s, ad, _ = (np.mean([p[j] for p in mix], 0) for j in range(3)); i, ww = weigh(s, None); out[a, 5] = float(ww @ (y[i] + ad[i]))
    def mixed(a, w, new, o): mix = [tuple(2 * k * x for x in p) for k, ps in ((w, new), (1 - w, o)) if k > 0 for p in ps]; s, ad, _ = (np.sum([p[j] for p in mix], 0) / 2 / 2 for j in range(3)); i, ww = weigh(s, None); y = F["y"][F["st"][a]:F["st"][a] + F["n"][a]]; return float(ww @ (y[i] + ad[i]))
    for a, new in S[0].items():
        o = S[1].get(a); v = int(yr[a]); t = day[a] - LEAD
        if o: out[a, 6] = mixed(a, float(np.clip((t - D(v - 1, 11, 1)) / (D(v, 3, 1) - D(v - 1, 11, 1)), 0, 1)), new, o)       # on November 1 all old, on March 1 all new
    pickle.dump(dict(ids=A["id"][C[0][1]["i"]], out=out, yr=yr, ar=C[0][2]["ar"], learned={w: {v: len(VQ[v][0]) for v in ys} for w, _, _, VQ, _ in C}), open(K.CACHE / "err" / f"handover{K.TAG}.pkl", "wb")); print("saved", K.FROM, n)
if __name__ == "__main__": main()
