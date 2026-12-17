"""Which kinds of deed really mark an odd deal? (2026-12-16.) The first version of the deed rules dropped 30% of all sales, far too many to be odd ones. Every sale stays in here (list _new), the new model values all of
them, and each kind is compared with ordinary sales. 2003 to 2015 sales, judged on 2008 to 2015. Written before any result was seen.
A kind is left out only when its sales are really priced differently: typical miss at least 1.25 times that of ordinary sales, p under 0.05 (rank test, Holm over the kinds). The same test is run for the price rule
(odd for its area), where it must hold by construction, so that one is only reported. Saves err/factors/deeds_kinds.json"""
import sys
from combo_c import *
from scipy.stats import mannwhitneyu
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines"))
import deed_facts as DF
def main():
    prep("_new", 2008, D(2016, 1, 1)); V = versions("_new")["new, one voice"]; o = many_({"v": V}, 2008, D(2016, 1, 1), groups=2); e = {i: (o["v", 0][0][i][0] + o["v", 1][0][i][0]) / 2 for i in o["v", 0][0]}; J = json.loads((DF.OUT / "deed_facts.json").read_text()); g = {}
    for i, x in e.items(): v = J.get(i); g.setdefault(DF.problem(v) or ("no matching record" if not v else "ordinary"), []).append(x)
    for i, x in e.items():
        v = J.get(i)
        if v and not DF.problem(v) and "bank" in v["seller"]: g.setdefault("bank seller", []).append(x)
        if v and DF.problem(v) == "government or charity":
            for w in ("seller", "buyer"):
                for k in ("government", "charity"):
                    if k in v[w]: g.setdefault(f"{k} {w}", []).append(x)
        if v and v["type"] not in ("DEED", "DEEDO"): g.setdefault("type " + v["type"], []).append(x)
    b = np.array(g["ordinary"]); m = lambda q: 100 * float(np.median(np.abs(np.expm1(q)))); R = {}
    for k, x in sorted(g.items(), key=lambda t: -len(t[1])):
        x = np.array(x)
        if len(x) >= 10: R[k] = [len(x), m(x), m(x) / m(b), 100 * float(np.expm1(np.median(-x))), float(mannwhitneyu(np.abs(x), np.abs(b)).pvalue)]; print(f"{k:28s} n {len(x):5d} typical miss {R[k][1]:.1f}% ratio {R[k][2]:.2f} lean of the real price against ours {R[k][3]:+.0f}% p {R[k][4]:.2e}", flush=True)
    json.dump(R, open(OUT_ / "deeds_kinds.json", "w"), indent=1)
if __name__ == "__main__": main()
