"""With every part of the score counting the same. Step 4 cut down to what steps 1 and 2 do not already cover (the user's question, 2026-12-16). Every fact of a lot is in step 1 and the sale's own facts are in step 2, so only what needs two lots is new: how far apart
they are and how long ago it sold. Rule: judged on 2008 to 2015 (decide) and shown on 2016 to 2024. Three groups of seeds. Saves err/factors/slim_equal.json"""
import combo_c as CC
from combo2 import *
R = {}
for nm, first, end in (("2008 to 2015", 2008, D(2016, 1, 1)), ("2016 to 2024", 2016, D(2025, 1, 1))):
    prep("_od0~_od2", first, end); V = {**CC.versions("_od0~_od2")["new, one voice"], "cap": 2.414}; S3 = {"fundamentals": ("fundamentals_gap",), "sale date": ("years_before",)}
    VS = {"9 topics (installed)": V, "9 topics, all parts equal": {**V, "flat": True}, "steps 1, 2 and date, equal": {**V, "topics": S3, "flat": True}, "steps 1, 2, date and distance, equal": {**V, "topics": {**S3, "distance": ("dist_km", "same_nta")}, "flat": True}}
    o = many_(VS, first, end, groups=3); print("\n" + nm); R[nm] = compare(o, list(VS), "9 topics (installed)", groups=3)
    for n in VS: r = R[nm][n]; e = [np.median(100 * np.abs(np.expm1([v[0] for v in o[n, g][0].values()]))) for g in range(3)]; r["median3"] = float(np.mean(e)); print(f"   {n:32s} typical miss {np.mean(e):.1f}% runs {np.round(e, 1)} p {r['p']:.3f} distance {np.median([v[3] for v in o[n, 0][0].values()])*.621:.2f} mi")
json.dump(R, open(OUT_ / "slim_equal.json", "w"), indent=1)
