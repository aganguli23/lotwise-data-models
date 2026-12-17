"""The live engine (pure Python + SQL) must reproduce the trained model (arrays) on past sales. Run after ship.py."""
import json, math, pickle
from datetime import date, timedelta
import numpy as np
import core as K
from lotwise import db, lot_profile as LP
from lotwise.engines import devsite, land

def main():
    db.pool.open(); P = pickle.load(open(K.CACHE / "err" / "parity.pkl", "rb")); pc = LP.pca(); cols = LP.columns(); use = [cols.index(c) for c in pc["columns"]]; land._assess_shift = lambda b, t: 0.0; logs = set(pc["log_columns"]); dc, ds = [], []
    for i, c0, s0 in list(zip(P["ids"], P["comps"], P["site"]))[::4]:
        r = db.one("SELECT d.*, p.vec FROM dev_sites d JOIN lot_profiles_sites p USING (sale_id) WHERE sale_id = %s", (i,)); f = lambda k: land.num(r[k])
        z = [max(-10, min(10, ((math.log1p(max(x, 0)) if c in logs else x) - m) / s)) for c, m, s, x in zip(pc["columns"], pc["mean"], pc["std"], (r["vec"][j] for j in use))]
        sub = {"bbl": r["primary_bbl"], "lat": r["lat"], "lon": r["lon"], "nta_code": r["nta_code"], "zonedist1": r["zonedist1"], "zoning_family": r["zoning_family"], "max_far": f("max_far"), "bsf": f("bsf"), "lotfront": f("lotfront"), "subway_dist_m": f("subway_dist_m"),
               "facts": {"cls": r["bldgclass_at_sale"], "gsf": 0. if str(r["bldgclass_at_sale"]).startswith("V") else f("bldgarea"), "city_value": f("city_value"), "year_built": f("year_built"), "homes": f("units_res"), "land": f("land_sf"), "lots": f("lots_in_sale"),
                         "far_up": math.log(max(f("bsf_qah"), f("bsf")) / f("bsf")), "overlay": float(r["overlay"]), "special": float(r["special"]), "pcs": [sum(a * b for a, b in zip(v, z)) for v in pc["components"]]}}
        o = devsite.fee_ppbsf(sub, (r["sale_date"] - timedelta(days=90)).isoformat(), exclude_bbl=r["primary_bbl"]); dc.append(math.log(o["base"]) - c0); ds.append(land.site(sub, r["sale_date"] - timedelta(days=90))["fundamentals"] - s0); assert 4 <= len(o["chosen"]) <= 8 and max(c["factors"]["dist_km"] for c in o["chosen"]) <= land.model()["comps"]["max_km"]
    for n, d in (("land value from the comp grid", dc), ("fundamentals score", ds)): d = np.abs(d); print(f"{n}: n={len(d)} median gap {100*np.median(d):.2f}%, 95% within {100*np.quantile(d, .95):.1f}%, worst {100*d.max():.0f}%")

if __name__ == "__main__": main()
