"""First look at the combined model on 2003 to 2015 sales, judged on 2008 to 2015 (2026-12-16). The settled choices together, then one change at a time. Saves err/factors/combo_a.json"""
from combo import *
PR = json.load(open(OUT_ / "proven.json"))["columns"]["proven only"]; ZONE, SHARE = {68, 69, 70}, {64}; CORE1 = (BASE1 - {9, 14} - set(range(35, 63))) | ZONE | SHARE; SEP = [k for k in range(NG) if k not in (*T4["asis_gap"], *T4["profile_gap"], *T4["permit_lag"])]
core = dict(tag="_03", s1=CORE1, s2=set(PR), k=5, topics=TOP, log=True)
VS = {"live model's choices": dict(tag="_03", s1=BASE1, s2=set(range(45)), k=5, topics=None, s4=set(range(NG))), "combined": core,
      "combined, separate gaps in step 4": {**core, "topics": None, "s4": SEP}, "combined, plain topics": {**core, "log": False}, "combined, location = distance only": {**core, "topics": {**TOP, "location": ("dist_km",)}},
      "combined, distance and neighborhood apart": {**core, "topics": {**{k: v for k, v in TOP.items() if k != "location"}, "distance": ("dist_km",), "neighborhood": ("same_nta",)}},
      "combined, no building topic": {**core, "topics": {k: v for k, v in TOP.items() if k != "what stands there"}}, "combined, no zoning topic": {**core, "topics": {k: v for k, v in TOP.items() if k != "density and zoning"}},
      "combined, step 1 without zoning type": {**core, "s1": CORE1 - ZONE}, "combined, step 1 without land share": {**core, "s1": CORE1 - SHARE}, "combined, step 1 without both new ones": {**core, "s1": CORE1 - ZONE - SHARE}, "combined, profile back in step 1": {**core, "s1": CORE1 | set(range(35, 63))},
      "combined, value as a building back": {**core, "s1": CORE1 | {9}}, "combined, overlay back": {**core, "s1": CORE1 | {14}}}
def main():
    o = many_(VS, 2008, D(2016, 1, 1)); R = compare(o, list(VS), "live model's choices"); print("\nagainst combined"); R2 = compare(o, list(VS), "combined"); json.dump(dict(live=R, combined=R2), open(OUT_ / "combo_a.json", "w"), indent=1)
    print({n: np.round(np.mean([w[1] for w in o[n, 0][1].values()], 0), 3).tolist() for n in ("combined",)})
if __name__ == "__main__": main()
