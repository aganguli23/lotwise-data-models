"""Odd prices: against which sales should a price look odd? (2026-12-16, with a wider set of facts at the user's request.) Only earlier sales of the last 3 years in the same borough are compared, no model is involved.
  no filter   every sale stays
  nearest     more than 3 robust deviations from its 15 nearest sales (installed)
  similar     the same against its 15 most similar sales, where similar counts distance, buildable size, land size, density, how built up it is, lots in the sale, city value, zoning type and vacant or not
  both        odd on both counts
Each filter cleans the training sales. All are judged on the same sales, the ones no filter calls odd, 2008 to 2015, two groups of seeds. Written before any result was seen: the best one wins only with p under 0.05
against the installed one, and a filter that makes ordinary sales significantly worse than no filter comes out. Saves err/factors/odd.json"""
import shutil, subprocess, psycopg
from psycopg.rows import dict_row
from combo_c import *
def odd(R, similar, MAD=3.0, LM=.25):
    R = sorted(R, key=lambda r: r["sale_date"]); f = lambda k, d=0.: np.array([float(r[k]) if r[k] is not None else d for r in R]); la, lo, y = f("lat"), f("lon"), np.log(f("price_per_bsf")); d = np.array([r["sale_date"].toordinal() for r in R]); b = np.array([r["borough_name"] for r in R]); bsf = np.maximum(f("bsf"), 1)
    z = lambda v: (v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-6); fam = np.array([r["zoning_family"] for r in R]); vac = np.array([str(r["bldgclass_at_sale"])[:1] == "V" for r in R]); Z = np.column_stack([z(np.log(bsf)), z(np.log(np.maximum(f("land_sf"), 1))), z(f("max_far")), np.minimum(f("bldgarea") / bsf, 2), np.log(f("lots_in_sale", 1)), np.clip(z(np.log(np.maximum(f("city_value"), 1) / bsf)), -3, 3)]); out = set()
    for k, r in enumerate(R):
        m = np.nonzero((b == b[k]) & (d < d[k]) & (d >= d[k] - 1096))[0]
        if len(m) < 8: continue
        km = np.hypot((la[m] - la[k]) * 111.2, (lo[m] - lo[k]) * 84.3); s = km if not similar else np.log(km + .1) ** 2 * (km > .9) + np.abs(Z[m] - Z[k]).sum(1) + (fam[m] != fam[k]) + (vac[m] != vac[k]) + km / 3
        m = m[np.argsort(s, kind="stable")[:15]]; mid = np.median(y[m]); q = max(1.4826 * np.median(np.abs(y[m] - mid)), LM)
        if abs(y[k] - mid) > MAD * q: out.add(r["sale_id"])
    return out
def main():
    with psycopg.connect("dbname=lotwise", row_factory=dict_row, autocommit=True) as cx:
        R = cx.execute("SELECT n.* FROM dev_sites_new n JOIN dev_sites_clean c USING (sale_id) WHERE n.usable_for_model AND NOT n.ppbsf_outlier AND coalesce(c.exclude_reason, '') NOT LIKE 'deed%'").fetchall(); a, b = odd(R, False), odd(R, True); drop = {"no filter": set(), "nearest": a, "similar": b, "both": a & b}; print(len(R), "sales, odd:", {k: len(v) for k, v in drop.items()}, flush=True)
        for j, (k, s) in enumerate(drop.items()):
            t = f"_od{j}"; cx.execute(f"DROP TABLE IF EXISTS dev_sites{t}"); cx.execute(f"CREATE TABLE dev_sites{t} AS SELECT n.* FROM dev_sites_new n JOIN dev_sites_clean c USING (sale_id) WHERE n.usable_for_model AND NOT n.ppbsf_outlier AND coalesce(c.exclude_reason, '') NOT LIKE 'deed%'"); cx.execute(f"DELETE FROM dev_sites{t} WHERE sale_id = ANY(%s)", (list(s),)); cx.execute(f"DROP TABLE IF EXISTS lot_profiles_sites{t}"); cx.execute(f"CREATE TABLE lot_profiles_sites{t} AS SELECT p.* FROM lot_profiles_sites_new p JOIN dev_sites{t} USING (sale_id)"); shutil.copy(K.CACHE / "err" / "buildings_03.npz", K.CACHE / "err" / f"buildings{t}.npz")
    prep("_od0", 2008, D(2016, 1, 1)); V = versions("_od0")["new, one voice"]; o = many_({k: {**V, "tag": f"_od{j}"} for j, k in enumerate(drop)}, 2008, D(2016, 1, 1), groups=2); clean = set(o["no filter", 0][0]) - a - b; O = {}
    for base in ("no filter", "nearest"): print("\\nordinary sales, against", base); O[base] = compare(o, list(drop), base, groups=2, only=clean)
    for k, s in (("nearest", a), ("similar", b), ("only nearest calls it odd", a - b), ("only similar calls it odd", b - a)): x = np.array([v[0] for i, v in o["no filter", 0][0].items() if i in s]); O["odd " + k] = [len(x), 100 * float(np.median(np.abs(np.expm1(x))))]; print(f"odd by {k}: {len(x)} judged sales, typical miss {O['odd ' + k][1]:.0f}%")
    json.dump(O, open(OUT_ / "odd.json", "w"), indent=1)
if __name__ == "__main__": main()
