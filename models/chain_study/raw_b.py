"""Which small set of raw topics should step 1 use? (2026-12-16.) 2003 to 2015 sales, judged on step 1's miss, 2007 to 2015. Only topics with published support for land or NYC prices are tried. Saves err/factors/raw_b.json"""
from peek import *
def main():
    prep("_03", 2008, D(2016, 1, 1)); g = [rgrp(x) for x in G["names"]]; r = lambda *ts: {RAW1 + j for j, x in enumerate(g) if x in ts}; P_, C_, S_, F_, Z_, A_, L_ = "position and distance to business centers", "community districts and boroughs", "subways and parks nearby", "flood zones and historic districts", "zoning labels", "allowed density by use", "lot size and shape"; CORE1 = (BASE1 - {9, 14} - set(range(35, 63))) | {64, 68, 69, 70}
    V = {"direct": CORE1, "all 246": CORE1 | r(*set(g)), "all but zoning labels": CORE1 | r(P_, C_, S_, F_, A_, L_), "centers": CORE1 | r(P_), "districts": CORE1 | r(C_), "centers + districts": CORE1 | r(P_, C_), "centers + districts + subways and parks": CORE1 | r(P_, C_, S_), "centers + districts + flood and historic": CORE1 | r(P_, C_, F_), "centers + districts + subways + flood": CORE1 | r(P_, C_, S_, F_),
         "today's 28 blends": BASE1 - {9}, "centers + districts, no zoning type": (CORE1 | r(P_, C_)) - {68, 69, 70}, "centers + districts, no land share": (CORE1 | r(P_, C_)) - {64}, "centers + districts, value as a building back": CORE1 | r(P_, C_) | {9}}
    for c in V.values(): fast1(c)
    y = G["y"]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], G["day"], side="right") + 2003; m = yr >= 2007; E = {n: np.abs(np.mean([h[G["i"]] for h in step1(c)], 0) - y)[m] for n, c in V.items()}; R = {}
    for n in V:
        R[n] = {}
        for b in ("direct", "all 246"): x = E[n] - E[b]; z = x[np.abs(x) > 1e-12]; R[n][b] = [100 * float(E[n].mean()), 100 * float(x.mean()), float(wilcoxon(z).pvalue) if len(z) else 1., [round(100 * float(x[(yr[m] >= a) & (yr[m] <= c)].mean()), 2) for a, c in ((2007, 2009), (2010, 2012), (2013, 2015))]]
        print(f"{n:48s} {len(V[n]):3d} inputs  error {R[n]['direct'][0]:.2f} | against direct {R[n]['direct'][1]:+.2f} p {R[n]['direct'][2]:.3f} {R[n]['direct'][3]} | against all 246 {R[n]['all 246'][1]:+.2f} p {R[n]['all 246'][2]:.3f}", flush=True)
    json.dump(R, open(OUT_ / "raw_b.json", "w"), indent=1)
if __name__ == "__main__": main()
