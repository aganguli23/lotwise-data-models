"""Would appraiser style adjustments to the comps help? (2026-12-14, read only). Picker = hand-set + CatBoost on sales from 2010, 90 day lead.
Each comp's log $/BSF is moved to the subject before averaging:
  time   borough price trend over the 2 years before the valuation date (neighborhood fixed effects, shrunk by its standard error) x comp age
  size   elasticity of $/BSF to buildable SF, FAR and frontage, from pre-test sales within neighborhood and year
  area   gap between the two neighborhoods' trailing median $/BSF
Strengths, number of comps and weight temperature are chosen on validation years with a picker that never saw them, then tested once.
Run like lead_time_test.py with arguments: <dir> 90 0 2010 2010"""
import itertools
import numpy as np
from scipy.stats import wilcoxon
import lead_time_test as L, fast_calibrate as FC

LEAD = 90

def trends(A, qs):
    """as of each month start: shrunk yearly log trend per borough."""
    ok = ~A["bad"] & ~A["coop"]; ly = np.log(np.maximum(A["ppbsf"], 1)); nta = np.unique(A["nta"], return_inverse=True)[1]; out = {}
    for b in set(A["boro"]):
        m = ok & (A["boro"] == b)
        for mo in sorted({(q["day"] - LEAD) // 30 for q in qs}):
            d = mo * 30; s = m & (A["day"] < d) & (A["day"] >= d - 730) & (A["permit_day"] < d)
            if s.sum() < 40: out[b, mo] = 0.; continue
            g, t, y = nta[s], A["day"][s] / 365.25, ly[s]; n = np.bincount(g); dm = lambda v: v - (np.bincount(g, v) / np.maximum(n, 1))[g]
            t, y = dm(t), dm(y); sxx = t @ t
            if sxx < 1: out[b, mo] = 0.; continue
            sl = t @ y / sxx; se2 = ((y - sl * t) ** 2).sum() / max(len(y) - (n > 0).sum() - 1, 1) / sxx; out[b, mo] = float(sl * .08 ** 2 / (.08 ** 2 + se2))
    return out

def main():
    tr, te, v, A = L.split(LEAD); core = lambda q: not A["flagged"][q["i"]] and A["rezoned"][q["i"]] <= q["day"] - LEAD
    te = [q for q in te if core(q)]; va = tr[v:]; ly = np.log(np.maximum(A["ppbsf"], 1))
    T = trends(A, va + te)
    lx = np.stack([np.log(np.maximum(A["bsf"], 1)), A["far"], np.log(np.maximum(A["front"], 10))], 1)
    def elastic(end):
        s = ~A["bad"] & ~A["coop"] & (A["day"] < end); g = np.unique(np.char.add(A["nta"][s].astype(str), (A["day"][s] // 365).astype(str)), return_inverse=True)[1]; n = np.bincount(g)
        dm = lambda c: c - (np.bincount(g, c) / n)[g]; return np.linalg.lstsq(np.stack([dm(c) for c in lx[s].T], 1), dm(ly[s]), rcond=None)[0]
    def pack(qs, f, beta):
        out = []
        for q in qs:
            s = f(q); o = np.argsort(-s, kind="stable")[:20]; c = q["c"][o]; d = q["day"] - LEAD; lv = FC.G["levels"][d]; i = q["i"]; a = lv.get(A["nta"][i])
            area = np.array([np.log(a / lv[n]) if a and n in lv else 0. for n in A["nta"][c]])
            out.append((s[o], ly[c], T[A["boro"][i], d // 30] * (d - A["day"][c]) / 365.25, (lx[i] - lx[c]) @ beta, area, ly[i]))
        return out
    def err(P, kt, ks, ka, k, temp):
        e = []
        for s, y, t, z, a, act in P:
            w = np.exp((s[:k] - s[0]) / temp); e.append(w @ (y + kt * t + ks * z + ka * a)[:k] / w.sum() - act)
        return np.array(e)
    f0, *_ = L.fit_cat(tr[:v], int(v * .85), L.ALL, 1, 0); b0 = elastic(va[0]["day"] - LEAD); PV = pack(va, f0, b0)
    f1, *_ = L.fit_cat(tr, v, L.ALL, 1, 0); b1 = elastic(L.T0); PT = pack(te, f1, b1)
    print("elasticities of $/BSF (log BSF, FAR, log frontage):", b1.round(3)); mb = np.isin([A["boro"][q["i"]] for q in te], ["Manhattan", "Brooklyn"])
    print("trend per year used in the test period, by borough (mean, min, max):", {b: tuple(np.round([np.mean(x), min(x), max(x)], 3)) for b in sorted(set(A["boro"])) for x in [[T[b, (q["day"] - LEAD) // 30] for q in te]]})
    base = (0, 0, 0, 5, .6); ref = np.abs(err(PT, *base))
    def show(nm, p):
        ev, et = err(PV, *p), err(PT, *p); a = np.abs(et); r = np.exp(et)
        print(f"{nm:34s} {str(p):28s} validation miss {L.med(ev):.1f} mean {np.abs(ev).mean():.4f} | TEST miss {L.med(et):.1f} mean {a.mean():.4f} lean {100*np.expm1(np.median(et)):+.1f} MN+BK miss {L.med(et[mb]):.1f} mean {a[mb].mean():.4f} p vs now {wilcoxon(a, ref).pvalue if p != base else 1:.2g}")
    show("now", base)
    for nm, p in (("market drift only, full", (1, 0, 0, 5, .6)), ("market drift only, half", (.5, 0, 0, 5, .6)), ("size only, full", (0, 1, 0, 5, .6)), ("size only, half", (0, .5, 0, 5, .6)), ("area only, half", (0, 0, .5, 5, .6)), ("10 comps", (0, 0, 0, 10, .6)), ("10 comps, flatter weights", (0, 0, 0, 10, 1.2))): show(nm, p)
    G = list(itertools.product((0, .5, 1), (0, .25, .5, .75, 1), (0, .25, .5, .75), (5, 8, 12, 20), (.6, 1., 1.5))); best = sorted(G, key=lambda p: np.abs(err(PV, *p)).mean())
    show("all, chosen on validation", best[0]); show("  runner up", best[1])
    t0 = [p for p in best if p[0] == 0][0]; show("best without market drift", t0)

if __name__ == "__main__": main()
