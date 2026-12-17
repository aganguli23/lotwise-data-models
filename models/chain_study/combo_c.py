"""The combined model on the cleaned sales list (2026-12-16). 2003 to 2015 sales, judged on 2008 to 2015 by the median miss and a rank based p value. Three groups of step 2 seeds, one model each.
RULES, written before any result was seen
  step 4   one voice per topic stays unless another option beats it with p under 0.05 (the user: accuracy wins when it is clear, a tie goes to the version that is easier to explain)
  step 1   the six raw topics stay unless a smaller set beats them
  value as a building is in step 1 (research and the first factor test support it). It added nothing on 2008 to 2015 once step 1 used the raw facts, and 0.8 points on the 2016 to 2024 trial, which the user saw before keeping it
  k        5 averaged models only if they make a lot's own value clearly steadier
Saves err/factors/combo_c.json"""
from combo import *
PR = json.load(open(OUT_ / "proven.json"))["columns"]["proven only"]; DIRECT1 = (BASE1 - {14} - set(range(35, 63))) | {64, 68, 69, 70}; SEP = [k for k in range(NG) if k not in (*T4["asis_gap"], *T4["profile_gap"], *T4["permit_lag"])]
def versions(tag):
    g = [rgrp(x) for x in G["names"]]; raw = {RAW1 + j for j, x in enumerate(g) if x != "zoning labels"}; S1 = DIRECT1 | raw; S2_ = set(PR) | {RAW2 + j for j, x in enumerate(g) if x == "subways and parks nearby"}; core = dict(tag=tag, s1=S1, s2=S2_, k=1, topics=TOP, log=True)
    return {"live choices": dict(tag=tag, s1=BASE1, s2=set(range(45)), k=1, topics=None, s4=set(range(NG))), "new, one voice": core, "installed": {**core, "cap": 2.414, "topics": {"step 1's gap": ("fundamentals_gap",), "sale date": ("years_before",), "distance": ("dist_km", "same_nta")}}, "new, separate gaps": {**core, "topics": None, "s4": SEP}, "new, all 246 in step 4": {**core, "topics": None, "s4": SEP, "raw4": True},
            "new, distance and neighborhood apart": {**core, "topics": {**{k: v for k, v in TOP.items() if k != "location"}, "distance": ("dist_km",), "same neighborhood": ("same_nta",)}},
            "new, no topics on zoning or building": {**core, "topics": {k: v for k, v in TOP.items() if k not in ("density and zoning", "what stands there")}},
            "new, without value as a building": {**core, "s1": S1 - {9}}, "new, step 2 without subways and parks": {**core, "s2": set(PR)}, "new, step 1 direct facts only": {**core, "s1": DIRECT1}}
def main(tag="_clean"):
    prep(tag, 2008, D(2016, 1, 1)); VS = versions(tag); o = many_(VS, 2008, D(2016, 1, 1), groups=3); R = {b: (print("\nagainst", b), compare(o, list(VS), b, groups=3))[1] for b in ("live choices", "new, one voice", "new, separate gaps")}; json.dump(R, open(OUT_ / f"combo_c{tag}.json", "w"), indent=1)
    p = lambda n, g: {i: x[0] for i, x in o[n, g][0].items()}
    for n in ("new, one voice", "new, separate gaps"): a, b = p(n, 0), p(n, 1); print(n, "how far a lot's value moves with another seed, median and 95th percentile:", np.round(100 * np.quantile([abs(np.expm1(a[i] - b[i])) for i in a], [.5, .95]), 1))
    I = o["new, one voice", 0][1]; print("share of the gap used:", {w: [round(I[w, v][0], 2) for v in range(2008, 2016)] for w in WINDOWS}); print("topic weights:", dict(zip([*TOP, "evidence"], np.round(np.mean([np.array(x[1]) / sum(x[1]) for x in I.values()], 0), 3).tolist())))
if __name__ == "__main__": main()
