"""The 2 mile limit (the user's decision, 2026-12-16): no sale farther than 2 miles is ever used, and a lot with fewer than 4 usable sales inside it is a special site. This only measures what it does, no other limit is tried.
Cleaned list, 2003 to 2015 sales, judged on 2008 to 2015. Saves err/factors/combo_e.json"""
import combo2 as C2
import combo_c as CC
from combo2 import *
def main():
    prep("_clean", 2008, D(2016, 1, 1)); V0 = CC.versions("_clean"); one, sep = V0["new, one voice"], V0["new, separate gaps"]; apart = {**one, "topics": {**{k: v for k, v in TOP.items() if k != "location"}, "distance": ("dist_km",), "same neighborhood": ("same_nta",)}}
    M2 = 3.219; VS = {"one voice, 5 km": one, "one voice, 2 miles": {**one, "cap": M2}, "separate gaps, 2 miles": {**sep, "cap": M2}, "one voice, 2 miles, distance on its own": {**apart, "cap": M2}}
    o = many_(VS, 2008, D(2016, 1, 1), groups=3); R = {}
    for b in ("one voice, 5 km", "one voice, 2 miles"): print("\nagainst", b); R[b] = compare(o, list(VS), b, groups=3)
    for n in VS: x = [v[3] for v in o[n, 0][0].values()]; R["km " + n] = float(np.median(x)); print(f"{n:40s} lots valued {len(x)}, typical distance of the picked sales {np.median(x):.2f} km")
    json.dump(R, open(OUT_ / "combo_e.json", "w"), indent=1)
if __name__ == "__main__": main()
