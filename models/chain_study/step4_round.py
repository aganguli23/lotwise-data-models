"""Which factors improve the final value when step 4 may weigh them? (the user's request, 2026-12-16.) Steps 1 and 2 stay as they are, step 3's share and step 4's weights are refitted each time. Written before any result.
BASE   step 1's gap, step 2's score, sale date, distance (with same neighborhood)
in     base plus one factor with its own learned weight        out    base without one of its parts
Judged on 2008 to 2015 sales by the size of the final miss, three groups of seeds. A factor joins when it lowers the miss with p under 0.10 after a false discovery correction, in at least 2 of 3 periods. The same numbers on
2016 to 2024 are shown afterwards and decide nothing. Saves err/factors/step4.json"""
import combo_c as CC
from combo2 import *
from factor_verdict import fdr
B = {"step 1's gap": ("fundamentals_gap",), "sale date": ("years_before",), "distance": ("dist_km", "same_nta")}; ONE4 = [k for k in GAPS if k not in ("fundamentals_gap", "years_before", "dist_km", "same_nta", "profile_gap")]
def main():
    R = {}
    for nm, first, end, eras in (("2008 to 2015", 2008, D(2016, 1, 1), ((2008, 2009), (2010, 2012), (2013, 2015))), ("2016 to 2024", 2016, D(2025, 1, 1), ((2016, 2018), (2019, 2021), (2022, 2024)))):
        prep("_od0~_od2", first, end); V = {**CC.versions("_od0~_od2")["new, one voice"], "cap": 2.414, "topics": B}; VS = {"base": V, **{f"in {k}": {**V, "topics": {**B, k: (k,)}} for k in ONE4}, **{f"out {t}": {**V, "topics": {a: b for a, b in B.items() if a != t}} for t in B}, "in all of them": {**V, "topics": {**B, **{k: (k,) for k in ONE4}}}}
        o = many_(VS, first, end, groups=3); ids = sorted(set.intersection(*[set(o[n, g][0]) for n in VS for g in range(3)])); yr = np.array([int(np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], o["base", 0][0][i][1], side="right") + 2003) for i in ids]); m = {n: np.mean([[abs(o[n, g][0][i][0]) for i in ids] for g in range(3)], 0) for n in VS}; md = lambda n: float(np.mean([np.median(100 * np.abs(np.expm1([o[n, g][0][i][0] for i in ids]))) for g in range(3)])); T = {}
        for n in VS:
            if n == "base": continue
            x = (m["base"] - m[n]) if n.startswith("in") else (m[n] - m["base"]); z = x[np.abs(x) > 1e-12]; w = float(np.mean([v[1][list(VS[n]["topics"]).index(n[3:])] / max(sum(v[1]), 1e-9) for v in o[n, 0][1].values()])) if n[3:] in VS[n]["topics"] else None; T[n] = [100 * float(x.mean()), float(wilcoxon(z).pvalue) if len(z) > 20 else 1., [round(100 * float(x[(yr >= a) & (yr <= b)].mean()), 2) for a, b in eras], md(n), w]
        one = [n for n in T if n.startswith("in ") and n != "in all of them"]; [T[n].append(float(q)) for n, q in zip(one, fdr([T[n][1] for n in one]))]; print(f"\n{nm}: {len(ids)} sales, base {md('base'):.1f}%", flush=True); R[nm] = {"base": md("base"), **T}
        for n, v in sorted(T.items(), key=lambda t: -t[1][0]): print(f"  {n:24s} gain {v[0]:+.2f} p {v[1]:.3f}" + (f" q {v[5]:.3f}" if len(v) > 5 else "        ") + f" periods {v[2]} typical {v[3]:.1f}%" + (f" weight {v[4]:.0%}" if v[4] is not None else "") + (" JOINS" if len(v) > 5 and v[0] > 0 and v[5] < .1 and sum(e > 0 for e in v[2]) >= 2 else ""), flush=True)
    json.dump(R, open(OUT_ / "step4.json", "w"), indent=1)
if __name__ == "__main__": main()
