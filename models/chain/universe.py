"""Writes universe.json: the inputs of every step, from the results of the factor study (chain_study/, pipelines/.cache/err/factors). Run once after the study, from lotwise/final/api"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "chain_study"))
from combo2 import *
import combo_c as CC
def main():
    prep("_od0~_od2", 2016, D(2025, 1, 1)); V = CC.versions("x")["new, one voice"]; names1 = [*S2.DIRECT, "neighborhood level", "own last sale", "years since own last sale", "price trend", *[f"class {c}" for c in K.CLASSES[:9]], *[f"in {b}" for b in ("Manhattan", "Brooklyn", "Queens", "Bronx")], *[f"blend {j}" for j in range(28)], "split", "land share of city value", "-", "-", "-", "residential", "commercial", "manufacturing", "-", *G["names"]]
    names2 = [*VN, *[f"gap {k}" for k in SIM], *[f"sale {k}" for k in names1[:63]], "sale split", "seller company", "seller institution", "sale manufacturing", "sale commercial", *[f"sale {k}" for k in G["names"]]]
    u = {"site": sorted(int(k) for k in V["s1"]), "sale": sorted(int(k) for k in V["s2"]), "topics": {k: list(v) for k, v in TOP.items()}, "log": list(LOGS), "limit_km": 2.414, "raw": G["names"]}; u["site_names"], u["sale_names"] = [names1[k] for k in u["site"]], [names2[k] for k in u["sale"]]; (H / "universe.json").write_text(json.dumps(u, indent=1)); print(len(u["site"]), "site inputs,", len(u["sale"]), "sale inputs:", u["sale_names"]); print(u["site_names"][:45])
if __name__ == "__main__": main()
