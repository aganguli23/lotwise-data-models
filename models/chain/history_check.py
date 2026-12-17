"""The live engine must say what the trained models of each time say: past sales valued by the app as of 90 days before the sale, against handover.py (run it first)."""
import json, math, pickle, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "areas"))
from base import *
from lotwise import db, lot_profile as LP
from lotwise.engines import devsite, land
def subjects(ids):
    pc = LP.pca(); cols = LP.columns(); use = [cols.index(c) for c in pc["columns"]]; logs = set(pc["log_columns"])
    for r in db.all(f"SELECT d.*, p.vec FROM dev_sites{K.TAG} d JOIN lot_profiles_sites{K.TAG} p USING (sale_id) WHERE sale_id = ANY(%s)", (list(ids),)):
        f = lambda k: land.num(r[k]); z = [max(-10, min(10, ((math.log1p(max(x, 0)) if c in logs else x) - m) / s)) for c, m, s, x in zip(pc["columns"], pc["mean"], pc["std"], (r["vec"][j] for j in use))]
        yield r, {"bbl": r["primary_bbl"], "lat": r["lat"], "lon": r["lon"], "nta_code": r["nta_code"], "zonedist1": r["zonedist1"], "zoning_family": r["zoning_family"], "max_far": f("max_far"), "bsf": f("bsf"), "lotfront": f("lotfront"), "subway_dist_m": f("subway_dist_m"),
            "facts": {"cls": r["bldgclass_at_sale"], "gsf": 0. if str(r["bldgclass_at_sale"]).startswith("V") else f("bldgarea"), "city_value": f("city_value"), "year_built": f("year_built"), "homes": f("units_res"), "land": f("land_sf"), "lots": f("lots_in_sale"), "far_up": math.log(max(f("bsf_qah"), f("bsf")) / f("bsf")), "overlay": float(r["overlay"]), "special": float(r["special"]), "assess_land": f("assess_land"), "model": land.model()["version"], "raw": z}}
def main():
    H = pickle.load(open(K.CACHE / "err" / f"handover{K.TAG}.pkl", "rb")); at = {str(k): a for k, a in zip(H["ids"], range(len(H["ids"]))) if np.isfinite(H["out"][a, 6]) and H["yr"][a] >= 2014 and a % 3 == 0}; land._assess_shift = lambda b, t: 0.0; R = []; db.pool.open()
    for r, s in subjects(at): a = at[r["sale_id"]]; o = devsite.fee_ppbsf(s, (r["sale_date"] - timedelta(days=90)).isoformat(), exclude_bbl=r["primary_bbl"]); R.append((r["sale_year"], math.log(o["base"]) - H["out"][a, 6], math.log(o["base"]) - H["out"][a, 0]))
    R = np.array(R); p = lambda x: f"{100*np.expm1(np.median(np.abs(x))):5.2f}%"; print("live engine against the trained models of the time: year, sales, typical gap, 95% within, miss on the sale")
    for v in [v for v in range(2014, NOW + 1) if (R[:, 0] == v).any()] + [0]: m = (R[:, 0] == v) if v else R[:, 0] > 0; print(v or "all ", m.sum(), p(R[m, 1]), f"{100*np.expm1(np.quantile(np.abs(R[m, 1]), .95)):.1f}%", p(R[m, 2]))
if __name__ == "__main__": main()
