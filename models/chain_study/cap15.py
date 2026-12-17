"""A 1.5 mile limit against the approved 2 miles (the user's request, 2026-12-16). Cleaned list, judged on 2008 to 2015, three groups of seeds."""
import combo_c as CC
from combo2 import *
prep("_clean", 2008, D(2016, 1, 1)); one = CC.versions("_clean")["new, one voice"]; VS = {"2 miles": {**one, "cap": 3.219}, "1.5 miles": {**one, "cap": 2.414}}; o = many_(VS, 2008, D(2016, 1, 1), groups=3); R = {"same lots": compare(o, list(VS), "2 miles", groups=3)}
for n in VS: e = o[n, 0][0]; R[n] = [len(e), float(np.median([v[3] for v in e.values()]))]; print(n, "lots valued", len(e), "typical distance", round(R[n][1] * .621, 2), "miles")
lost = set(o["2 miles", 0][0]) - set(o["1.5 miles", 0][0]); print("lots that lose their value:", len(lost), {AREAS[a]: sum(o["2 miles", 0][0][i][2] == a for i in lost) for a in range(3)}); json.dump(R, open(OUT_ / "cap15.json", "w"), indent=1)
