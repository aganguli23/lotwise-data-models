"""The final trial on 2016 to 2024, four versions at the user's request (2026-12-16, 08:26): a 1.5 or 2 mile limit, with or without the wider odd price filter. Every lot is valued and judged in all four, odd ones too.
The filter only decides which sales teach the model and may be comps. Three groups of seeds. Also shown without the odd priced sales. Every other choice was made on 2003 to 2015. Saves err/factors/trial4.json, trial4.pkl"""
import combo_c as CC
from combo2 import *
def main():
    first, end = 2016, D(2025, 1, 1); prep("_od0~_od2", first, end); V = CC.versions("x")["new, one voice"]; odd = {str(A["id"][i]) for i in G["i"] if G["odd"][i]}; lots = int((G["day"] >= D(2016, 1, 1)).sum()); VS = {f"{m} miles, {'odd price filter' if t else 'no filter'}": {**V, "cap": c, "tag": "_od0~_od2" if t else "_od0"} for t in (1, 0) for m, c in (("1.5", 2.414), ("2", 3.219))}; o = many_(VS, first, end, groups=3); R = {}
    z = np.load(K.CACHE / "err" / "final_test.npz"); H = pickle.load(open(K.CACHE / "err" / "handover_03.pkl", "rb")); old = {str(i): float(e) for i, e, t in zip(H["ids"], z["agreed version"], z["t"]) if t}; pickle.dump({k: {g: {i: v[:4] for i, v in o[k, g][0].items()} for g in range(3)} for k in VS} | {"old": old, "odd": odd, "info": {k: o[k, 0][1] for k in VS}}, open(OUT_ / "trial4.pkl", "wb"))
    ape = lambda x: 100 * np.abs(np.expm1(np.array(x))); ids = sorted(set.intersection(*[set(o[k, 0][0]) for k in VS])); sets = {"all lots": ids, "without the odd priced sales": [i for i in ids if i not in odd], "lots the old model was judged on": [i for i in ids if i in old], "lots the old model was judged on, without the odd ones": [i for i in ids if i in old and i not in odd]}; print("lots in the list", lots, "| odd", len([i for i in ids if i in odd]), "|", {k: len(v) for k, v in sets.items()})
    for s, I in sets.items():
        print("\\n" + s, len(I)); R[s] = {"n": len(I)}
        if "old" in s: R[s]["old"] = float(np.median(ape([old[i] for i in I]))); print(f"  {'old model':34s} {R[s]['old']:.1f}%")
        for k in VS:
            m = [float(np.median(ape([o[k, g][0][i][0] for i in I]))) for g in range(3)]; r = R[s][k] = {"median": float(np.mean(m)), "runs": m}; t = f"  {k:34s} {np.mean(m):.1f}%  runs {np.round(m, 1)}"
            if "old" in s: a = np.mean([[abs(o[k, g][0][i][0]) for i in I] for g in range(3)], 0); b = np.abs([old[i] for i in I]); r["p"] = float(wilcoxon(a - b).pvalue); t += f"  against old p {r['p']:.4f}"
            print(t, flush=True)
    for k in VS: x = o[k, 0][0]; R[k] = dict(valued=len(x), km=float(np.median([v[3] for v in x.values()]))); print(f"{k:34s} valued {len(x)} of {lots}, typical distance {R[k]['km']*.621:.2f} miles")
    json.dump(R, open(OUT_ / "trial4.json", "w"), indent=1)
if __name__ == "__main__": main()
