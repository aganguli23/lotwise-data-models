"""Lotwise structure comps (ground lease + air rights), Manhattan: real OCR-verified comps + 2x synthetic.

Inputs (paths passed in): OCR classification (final.json), ACRIS API pull (api.json), Manhattan PLUTO, NTA 2020
polygons, MTA subway stations, Lotwise batch1 dev-site sales (fee comps) and the Lotwise FAR lookup.

Pipeline
  1. PLUTO lots -> Lotwise BSF fields (FAR lookup, narrow street, no bonuses; PLUTO FAR fallback flagged), NTA 2020 by
     point-in-polygon, subway distance.
  2. NTA adjacency graph (polygons touching).
  3. Fee surface: log $/BSF of Manhattan batch1 dev-site sales = year index + NTA effect, NTA effects smoothed over the
     adjacency graph (Gaussian Markov random field / ridge on graph Laplacian).
  4. Real comps normalized to the Lotwise comp schema + structure-specific fields.
  5. Structure ratio surfaces (air rights $/SF of rights / fee $/BSF; ground lease consideration $/BSF / fee $/BSF),
     smoothed the same way.
  6. Synthetic comps: 2 per real record, same tier mix; location = own NTA / adjacent NTA / anywhere (35/40/25);
     date jittered; price = fee surface x smoothed ratio x lognormal noise sized to the real residual spread.
  7. Outputs: xlsx + json (+ DB-ready structure_comps rows).

usage: python build_structure_comps.py <scratch_dir> <lotwise_dir> <env_file> <out_dir>
"""
import json, math, re, sys, urllib.parse, urllib.request
from datetime import date, timedelta

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

S, LW, ENV, OUT = sys.argv[1:5]
RNG = np.random.default_rng(20261119)
TODAY = date(2026, 11, 23)

# ---------------------------------------------------------------- 0. inputs
final = json.load(open(f"{S}/work/final.json"))
api = json.load(open(f"{S}/work/api.json"))
pl = pd.DataFrame(json.load(open(f"{S}/sx/pluto_mn.json")))
ntas = json.load(open(f"{S}/sx/nta2020_mn.json"))
stations = pd.DataFrame(json.load(open(f"{S}/sx/subway.json")))
far = pd.read_csv(f"{LW}/final/data/zoning_far_lookup.csv")
fee = pd.read_csv(f"{LW}/data-batch1/csv/dev_site_sales.csv", dtype={"primary_bbl": str})
tok = next(l.split("=", 1)[1].strip().strip('"') for l in open(ENV) if l.startswith("SOCRATA_APP_TOKEN="))


def soql(ds, p):
    r = urllib.request.Request(f"https://data.cityofnewyork.us/resource/{ds}.json?" + urllib.parse.urlencode(p),
                               headers={"X-App-Token": tok})
    return json.load(urllib.request.urlopen(r, timeout=180))


# ---------------------------------------------------------------- 1. PLUTO -> Lotwise lot fields
num = ["lotarea", "bldgarea", "builtfar", "residfar", "commfar", "facilfar", "latitude", "longitude", "numfloors",
       "yearbuilt", "lotfront", "lotdepth", "assessland", "assesstot"]
for c in num:
    pl[c] = pd.to_numeric(pl.get(c), errors="coerce")
pl["bbl"] = pl.bbl.astype(str).str.replace(r"\.0+$", "", regex=True).str.zfill(10)
far["max_far_wide"] = far[["resid_far_wide", "commercial_far", "manufacturing_far"]].max(axis=1)
pl = pl.merge(far[["zoning_code", "table_kind", "max_far_narrow", "max_far_wide", "max_far_qah_narrow", "max_far_use",
                   "wide_narrow_differs"]], left_on="zonedist1", right_on="zoning_code", how="left")
pl["pluto_max_far"] = pl[["residfar", "commfar", "facilfar"]].max(axis=1)
pl["far_source"] = np.where(pl.max_far_narrow.notna(), "lotwise_far_lookup", np.where(pl.pluto_max_far > 0, "pluto_fallback", "unresolved"))
pl["max_far"] = pl.max_far_narrow.fillna(pl.pluto_max_far)
# districts with no table FAR and no PLUTO FAR (e.g. Battery Park City "BPC"): use the built FAR so BSF = existing floor area
proxy = (pl.max_far.isna() | pl.max_far.eq(0)) & pl.builtfar.gt(0)
pl.loc[proxy, "max_far"] = pl.loc[proxy, "builtfar"]; pl.loc[proxy, "far_source"] = "builtfar_proxy"
pl["max_far_wide"] = pl.max_far_wide.fillna(pl.max_far)
pl["max_far_qah"] = pl.max_far_qah_narrow.fillna(pl.max_far)
pl["bsf"] = (pl.lotarea * pl.max_far).round(0)
pl["bsf_wide"] = (pl.lotarea * pl.max_far_wide).round(0)
pl["bsf_qah"] = (pl.lotarea * pl.max_far_qah).round(0)
pl["unused_bsf"] = (pl.bsf - pl.bldgarea).clip(lower=0)
pl["zoning_family"] = pl.zonedist1.fillna("").str.extract(r"^([A-Z]+)")[0].map(
    {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}).fillna("Other/Unknown")
pl.loc[pl.table_kind.eq("paired M/R (mixed use)"), "zoning_family"] = "Mixed use (M/R)"
pl["mih"] = (pl[[c for c in ("mih_opt1", "mih_opt2", "mih_opt3") if c in pl]] == "Y").any(axis=1).map({True: "Y", False: "N"})
pl["split_zone"] = pl.zonedist2.notna().map({True: "Y", False: "N"})
pl["special_district"] = pl.spdist1.notna().map({True: "Y", False: "N"})
pl["commercial_overlay"] = pl.overlay1.notna().map({True: "Y", False: "N"})
pl["is_condo_billing_lot"] = pl.bbl.str[-4:].astype(int).between(7501, 7599)

# NTA 2020 point-in-polygon
polys = {n["nta2020"]: shape(n["the_geom"]) for n in ntas}
nta_meta = {n["nta2020"]: {"nta_name": n["ntaname"], "nta_type": n.get("ntatype"), "cdta": n.get("cdta2020")} for n in ntas}
codes = list(polys)
tree = STRtree([polys[c] for c in codes])
def nta_of(lat, lon):
    if not (lat == lat and lon == lon):
        return None
    pt = Point(lon, lat)
    for i in tree.query(pt):
        if polys[codes[i]].contains(pt):
            return codes[i]
    i = tree.nearest(pt)
    return codes[i]
pl["nta_code"] = [nta_of(a, b) for a, b in zip(pl.latitude, pl.longitude)]

# subway distance (haversine to nearest station)
st = stations.astype({"gtfs_latitude": float, "gtfs_longitude": float})
sla, slo = np.radians(st.gtfs_latitude.values), np.radians(st.gtfs_longitude.values)
def subway_m(lat, lon):
    if not (lat == lat):
        return None
    la, lo = math.radians(lat), math.radians(lon)
    d = np.sin((sla - la) / 2) ** 2 + math.cos(la) * np.cos(sla) * np.sin((slo - lo) / 2) ** 2
    return float(round(2 * 6371000 * np.arcsin(np.sqrt(d)).min()))
pl["subway_dist_m"] = [subway_m(a, b) for a, b in zip(pl.latitude, pl.longitude)]
P = pl.set_index("bbl")

# ---------------------------------------------------------------- 2. adjacency
adj = {c: set() for c in codes}
for i, a in enumerate(codes):
    for b in codes[i + 1:]:
        if polys[a].buffer(0.0003).intersects(polys[b]):
            adj[a].add(b); adj[b].add(a)
cent = {c: polys[c].centroid for c in codes}


def graph_smooth(obs: dict, prior_mean: float, lam: float, tau: float, obs_var: float) -> dict:
    """Posterior mean of NTA effects: minimize sum_obs (y-theta)^2/obs_var + lam*sum_edges (theta_i-theta_j)^2
    + tau*sum (theta-prior)^2.  obs = {nta: [values]}."""
    idx = {c: i for i, c in enumerate(codes)}
    n = len(codes)
    A = np.zeros((n, n)); bvec = np.zeros(n)
    for c, ys in obs.items():
        if c in idx:
            A[idx[c], idx[c]] += len(ys) / obs_var; bvec[idx[c]] += sum(ys) / obs_var
    for a in codes:
        for b in adj[a]:
            i, j = idx[a], idx[b]
            A[i, i] += lam; A[i, j] -= lam
    A += np.eye(n) * tau; bvec += tau * prior_mean
    th = np.linalg.solve(A, bvec)
    return {c: float(th[idx[c]]) for c in codes}


# ---------------------------------------------------------------- 3. fee surface (Lotwise batch1, Manhattan)
fm = fee[(fee.borough_name == "Manhattan") & (fee.usable_for_model == "Y") & (fee.ppbsf_outlier == "N")].copy()
fm["lp"] = np.log(fm.price_per_bsf)
yr = fm.groupby("sale_year").lp.median()
yr_s = yr.rolling(3, center=True, min_periods=1).mean()            # smoothed Manhattan year index (log)
YEAR_IDX = {int(y): float(v) for y, v in yr_s.items()}
def year_idx(y):
    ys = sorted(YEAR_IDX)
    y = min(max(y, ys[0]), ys[-1])
    return YEAR_IDX[y]
fm["resid"] = fm.lp - fm.sale_year.map(year_idx)
fee_obs = fm.groupby("nta").resid.apply(list).to_dict()
fee_var = float(fm.resid.var())
FEE_NTA = graph_smooth(fee_obs, 0.0, lam=1.5, tau=0.3, obs_var=fee_var)
def fee_surface(nta, y):
    return math.exp(year_idx(y) + FEE_NTA.get(nta, 0.0))


# ---------------------------------------------------------------- 4. real comps -> Lotwise schema
def norm_date(d):
    if not d:
        return None
    m = re.match(r"^(\d{2})-(\d{2})-(\d{4})", str(d))
    return f"{m.group(3)}-{m.group(1)}-{m.group(2)}" if m else str(d)[:10]


def lots_for(doc_id):
    out = []
    for l in api["legals"].get(doc_id, []):
        b = f"{l['borough']}{int(l['block']):05d}{int(l['lot']):04d}"
        if b not in [x["bbl"] for x in out]:
            out.append({"bbl": b, "air_rights": l.get("air_rights"), "property_type": l.get("property_type")})
    return out


def pluto_row(bbl):
    """PLUTO row for a lot; condo unit lots (1001-6999) map to the block's condo billing lot when unique."""
    if bbl in P.index:
        return P.loc[bbl], "direct"
    blk = bbl[:6]
    cand = P[(P.index.str[:6] == blk) & P.is_condo_billing_lot]
    if len(cand) >= 1:
        return cand.sort_values("lotarea", ascending=False).iloc[0], "condo_unit_to_billing_lot"
    return None, "not_in_pluto"


MECH = [("93-3", "Hudson Yards ERY/district transfer (ZR 93-3x)"), ("81-6", "Grand Central / East Midtown transfer (ZR 81-6x)"),
        ("81-74", "Theater Subdistrict transfer/bonus (ZR 81-74x)"), ("75-42", "Landmark transfer, Madison Ave (ZR 75-42)"),
        ("74-79", "Landmark transfer (ZR 74-79)"), ("74-71", "Landmark special permit (ZR 74-711)"),
        ("98-", "West Chelsea / High Line transfer (ZR 98)"), ("66-", "Special district transfer")]
def mechanism(zr, note):
    s = (zr or "") + " " + (note or "")
    if "light and air" in s.lower() or "light/air" in s.lower():
        return "Light and air easement"
    for k, v in MECH:
        if k in s:
            return v
    return "Zoning lot merger / ZLDA (ZR 12-10)"


def lease_event(r):
    n = (r.get("note") or "").lower(); f = r["folder"]
    if f.startswith("Assignment"):
        return "assignment"
    if f.startswith("Termination"):
        return "termination"
    if "amend" in n or "extension" in n or "extended" in n:
        return "amendment/extension"
    if "sublease" in n:
        return "sublease"
    return "new/memorandum"


base_cols = ["comp_id", "structure", "is_synthetic", "synthetic_parent_id", "source", "source_doc_id", "crfn", "doc_type",
             "deal_date", "deal_year", "borough_name", "nta_code", "nta_name", "primary_bbl", "all_bbls", "lots_in_deal",
             "address", "zonedist1", "zoning_family", "split_zone", "special_district", "spdist1", "commercial_overlay",
             "mih", "land_sf", "max_far", "max_far_wide", "far_source", "bsf", "bsf_wide", "bsf_qah", "bldgarea",
             "unused_bsf", "builtfar", "bldgclass", "landuse", "yearbuilt", "numfloors", "owner_name", "condo_unit_mapping",
             "subway_dist_m", "dob_nb_filings", "lat", "lon"]


def lot_fields(row, how):
    if row is None:
        return {}
    g = lambda k: (None if pd.isna(row.get(k)) else row.get(k))
    return {"primary_bbl": row.name, "address": g("address"), "nta_code": g("nta_code"), "zonedist1": g("zonedist1"),
            "zoning_family": g("zoning_family"), "split_zone": g("split_zone"), "special_district": g("special_district"),
            "spdist1": g("spdist1"), "commercial_overlay": g("commercial_overlay"), "mih": g("mih"), "land_sf": g("lotarea"),
            "max_far": g("max_far"), "max_far_wide": g("max_far_wide"), "far_source": g("far_source"), "bsf": g("bsf"),
            "bsf_wide": g("bsf_wide"), "bsf_qah": g("bsf_qah"), "bldgarea": g("bldgarea"), "unused_bsf": g("unused_bsf"),
            "builtfar": g("builtfar"), "bldgclass": g("bldgclass"), "landuse": g("landuse"), "yearbuilt": g("yearbuilt"),
            "numfloors": g("numfloors"), "owner_name": g("ownername"), "condo_unit_mapping": how,
            "subway_dist_m": g("subway_dist_m"), "lat": g("latitude"), "lon": g("longitude")}


real = []
for x in final["devr"]:
    lots = lots_for(x["doc_id"])
    rows = [(l["bbl"],) + pluto_row(l["bbl"]) for l in lots]
    rows = [r for r in rows if r[1] is not None]
    prim = max(rows, key=lambda r: (r[1]["lotarea"] or 0)) if rows else (None, None, "not_in_pluto")
    rec = {"structure": "air_rights", "is_synthetic": False, "source": "acris_ocr", "source_doc_id": x["doc_id"],
           "crfn": x["crfn"], "doc_type": x["doc_type"], "deal_date": norm_date(x["doc_date"]) or norm_date(x["recorded"]),
           "all_bbls": ";".join(l["bbl"] for l in lots), "lots_in_deal": len(lots), "tier": x["tier"], "review": x["review"],
           "notes": x["note"], "zr_sections": x["zr_sections"]}
    rec.update(lot_fields(prim[1], prim[2]))
    price = x["price"] if (x["price"] or 0) >= 10000 else None
    sf_stated = x["sf_transferred"]
    granting_unused = max([r[1]["unused_bsf"] or 0 for r in rows] or [0]) or None
    sf_used, sf_src = (sf_stated, "stated") if sf_stated else ((granting_unused, "derived_all_unused_max_lot") if x["tier"] == "B" else (None, None))
    rec.update({"price": price, "nominal_consideration": x["price"] if x["price"] and not price else None,
                "rights_sf_stated": sf_stated, "rights_sf": sf_used, "rights_sf_source": sf_src,
                "all_rights_language": x["all_rights_language"] == "Y",
                "transfer_mechanism": mechanism(x["zr_sections"], x["note"]),
                "granting_lot_unused_bsf_est": granting_unused})
    real.append(rec)

for x in final["lease"]:
    if x["gl_class"] not in ("GL", "GLL"):
        continue
    lots = lots_for(x["doc_id"])
    rows = [(l["bbl"],) + pluto_row(l["bbl"]) for l in lots]
    rows = [r for r in rows if r[1] is not None]
    prim = max(rows, key=lambda r: (r[1]["lotarea"] or 0)) if rows else (None, None, "not_in_pluto")
    unit = any(1001 <= int(l["bbl"][-4:]) <= 6999 for l in lots)
    rec = {"structure": "ground_lease", "is_synthetic": False, "source": "acris_ocr", "source_doc_id": x["doc_id"],
           "crfn": x["crfn"], "doc_type": x["doc_type"], "deal_date": norm_date(x["doc_date"]) or norm_date(x["recorded"]),
           "all_bbls": ";".join(l["bbl"] for l in lots), "lots_in_deal": len(lots), "tier": x["gl_class"], "review": x["review"],
           "notes": x["note"]}
    rec.update(lot_fields(prim[1], prim[2]))
    cons = x["consideration"] if (x["consideration"] or 0) >= 10000 else None
    yr0 = int(str(rec["deal_date"])[:4]) if rec.get("deal_date") else None
    exp = x["latest_expiration_year"]
    rec.update({"price": cons, "nominal_consideration": x["consideration"] if x["consideration"] and not cons else None,
                "lease_event": lease_event(x), "gl_class": x["gl_class"], "leased_premises": "condo unit(s)" if unit else "entire lot",
                "term_years_stated": x["term_years_stated"], "expiration_year": exp if (exp and yr0 and exp > yr0) else None,
                "years_remaining_at_deal": (exp - yr0) if (exp and yr0 and exp > yr0) else None,
                "ninety_nine_year_language": x["ninety_nine_yr"] == "Y",
                "stated_annual_rent": x["annual_rent"],
                "purchase_option": bool(re.search(r"purchase option|option to (acquire|purchase)|ROFO|right of first", x["note"] or "", re.I))})
    real.append(rec)

R = pd.DataFrame(real)
R["deal_date"] = pd.to_datetime(R.deal_date, errors="coerce")
R["deal_year"] = R.deal_date.dt.year
R["borough_name"] = "Manhattan"
R = R[R.nta_code.notna()].reset_index(drop=True)



# ---------------------------------------------------------------- 4b. audit decisions (curated, from the OCR review)
AUD = {r["comp_id"]: r for r in json.load(open(f"{OUT}/structure_comps_audit.json"))["rows"]}
R["comp_id"] = np.where(R.structure.eq("air_rights"), "AR-", "GL-") + R.source_doc_id
for col in ("decision", "reason", "modification", "pv_term_years", "pv_discount_rate_assumed", "implied_yr1_rent_flat",
            "implied_yr1_rent_2pct_bumps", "grantor_lessor", "grantee_lessee"):
    R[col] = R.comp_id.map(lambda c: AUD.get(c, {}).get(col))
R_EX = R[R.decision.eq("exclude") | R.decision.isna()].copy()
R = R[R.decision.isin(["include", "include_modified"])].reset_index(drop=True)


def fit_weight(r):
    m = (r.modification or "").lower()
    if r.comp_id == "GL-2021053100042001":
        return 0.0                                   # improved-property rent check (4 Charles), not a land comp
    if "bucket" in m:
        return 0.25                                  # program pricing / public landlord
    return 1.0 if r.decision == "include" else 0.5


R["fit_weight"] = [fit_weight(r) for _, r in R.iterrows()]
PRIOR = {"air_rights": 0.50, "ground_lease": 0.04}   # broker conventions: AR = 50% of land $/BSF; GL yr-1 rent = 4% of land value
K_PRIOR = 3.0                                        # prior counts as 3 comps in every NTA
LAM_NBR = 1.0                                        # each adjacent NTA link counts like ~1 comp of pull


def metrics(df):
    ar = df.structure.eq("air_rights"); gl = ~ar
    df["fee_surface_ppbsf_at_deal"] = [round(fee_surface(n, y), 2) if n and y == y else None for n, y in zip(df.nta_code, df.deal_year)]
    df["est_land_value_fee_surface"] = (df.fee_surface_ppbsf_at_deal * df.bsf).round(0)
    # engine-facing comp metric (what structure_comps.price / sf mean in the app)
    df["comp_metric_value"] = np.where(ar, df.price, df.implied_yr1_rent_flat)
    df["comp_metric_sf"] = np.where(ar, df.rights_sf, df.bsf)
    df["comp_metric_per_bsf"] = (df.comp_metric_value / df.comp_metric_sf).where(df.comp_metric_value.notna() & (df.comp_metric_sf > 0)).round(4)
    df["sf"] = df.comp_metric_sf
    df["price_per_sf"] = df.comp_metric_per_bsf
    df["price_per_bsf"] = df.comp_metric_per_bsf
    df["consideration_per_bsf"] = (df.price / df.bsf).where(gl & df.price.notna() & (df.bsf > 0)).round(2)
    df["price_per_land_sf"] = (df.price / df.land_sf).where(df.price.notna() & (df.land_sf > 0)).round(2)
    df["ratio_to_fee_surface"] = (df.comp_metric_per_bsf / df.fee_surface_ppbsf_at_deal).round(4)
    df["rent_pct_of_land_fee_surface"] = df.ratio_to_fee_surface.where(gl)
    df["ar_share_of_land_fee_surface"] = df.ratio_to_fee_surface.where(ar)
    df["comp_usable"] = df.comp_metric_per_bsf.gt(0) & df.fit_weight.gt(0)
    df["stated_rent_pct_of_land_value"] = (df.stated_annual_rent / df.est_land_value_fee_surface).where(gl).round(4)
    return df


R = metrics(R)

# ---------------------------------------------------------------- 5. NTA estimates shrunk toward the broker priors
def shrink_to_prior(obs_w: dict, prior: float, var: float) -> dict:
    """Per-NTA log level: minimize sum_w w(y-theta)^2/var + LAM_NBR*sum_edges (theta_i-theta_j)^2/var + K_PRIOR*(theta-prior)^2/var.
    Equivalent to: own comps (weighted) + neighbours' pull + the broker prior counted as K_PRIOR comps."""
    idx = {c: i for i, c in enumerate(codes)}; n = len(codes)
    A = np.eye(n) * K_PRIOR; b = np.full(n, K_PRIOR * prior)
    for c, yw in obs_w.items():
        for y, w in yw:
            A[idx[c], idx[c]] += w; b[idx[c]] += w * y
    for a in codes:
        for c2 in adj[a]:
            A[idx[a], idx[a]] += LAM_NBR; A[idx[a], idx[c2]] -= LAM_NBR
    th = np.linalg.solve(A, b)
    return {c: float(th[idx[c]]) for c in codes}


EST = {}
for s in ("air_rights", "ground_lease"):
    d = R[(R.structure == s) & R.comp_usable].copy()
    d["lr"] = np.log(d.ratio_to_fee_surface.astype(float))
    obs = {c: list(zip(g.lr, g.fit_weight)) for c, g in d.groupby("nta_code")}
    est = shrink_to_prior(obs, math.log(PRIOR[s]), float(d.lr.var()))
    resid = d.lr - d.nta_code.map(est)
    EST[s] = {"est": est, "prior": PRIOR[s], "n": len(d), "raw_sd": float(d.lr.std()),
              "resid_sd": float(np.sqrt(np.average(resid ** 2, weights=d.fit_weight))),
              "real_weighted_median_ratio": float(np.exp(np.median(d.lr)))}

# ---------------------------------------------------------------- 6. synthetic comps: 2 per audited, usable real comp
used_bbls = {"air_rights": set(R[R.structure == "air_rights"].primary_bbl), "ground_lease": set(R[R.structure == "ground_lease"].primary_bbl)}
for s_ in used_bbls:
    used_bbls[s_] |= set(R_EX[R_EX.structure == s_].primary_bbl)
cand_all = pl[pl.nta_code.notna() & pl.latitude.notna() & (pl.lotarea >= 1500) & ~pl.is_condo_billing_lot & pl.bsf.gt(0)].copy()
gl_classes = r"^(O|H|K|L|D|S|R|V|E|F|G|Z)"
cand_gl = cand_all[cand_all.bldgclass.fillna("").str.match(gl_classes) & (cand_all.lotarea >= 2000)]
lots_by_nta = {s: {n: g for n, g in (cand_all if s == "air_rights" else cand_gl).groupby("nta_code")} for s in EST}


def pick_nta(home, s):
    u = RNG.random()
    if u < 0.35 or not adj.get(home):
        return home
    if u < 0.75:
        return RNG.choice(sorted(adj[home]))
    wts = NTA_DEAL_W[s]
    return RNG.choice(list(wts), p=np.array(list(wts.values())) / sum(wts.values()))


def pick_lot(s, nta, need_sf=None):
    for tries in range(4):
        g = lots_by_nta[s].get(nta)
        if g is not None:
            g = g[~g.bbl.isin(used_bbls[s])]
            if need_sf:
                ok = g[g.unused_bsf >= need_sf * (1.0 if tries == 0 else 0.5)]
                g = ok if len(ok) else (g if tries >= 2 else ok)
            if len(g):
                r = g.iloc[RNG.integers(len(g))]
                used_bbls[s].add(r.bbl)
                return r
        nta = RNG.choice(sorted(adj[nta])) if adj.get(nta) else RNG.choice(codes)
    return None


ANCHOR = {"same": 0.45, "adjacent": 0.30, "far": 0.0}       # pull toward the real parent's own level
FIELD_SD = {"air_rights": 0.30, "ground_lease": 0.35}          # smooth NTA-level field shared by synthetic comps


def smooth_field(sd):
    idx = {c: i for i, c in enumerate(codes)}; n = len(codes)
    L = np.zeros((n, n))
    for a in codes:
        for b2 in adj[a]:
            L[idx[a], idx[a]] += 1; L[idx[a], idx[b2]] -= 1
    f = np.linalg.solve(np.eye(n) + 3 * L, RNG.normal(0, 1, n))
    f = (f - f.mean()) / f.std() * sd
    return {c: float(f[idx[c]]) for c in codes}


FIELD = {s: smooth_field(FIELD_SD[s]) for s in EST}
NTA_DEAL_W = {}
for s_ in EST:
    cnt = R[R.structure == s_].nta_code.value_counts().to_dict()
    NTA_DEAL_W[s_] = {c: cnt.get(c, 0) + 0.5 * sum(cnt.get(b2, 0) for b2 in adj[c]) + 0.5 for c in codes if c in lots_by_nta[s_]}
AFR_LT = {2016: 2.3, 2017: 2.7, 2018: 3.0, 2019: 2.8, 2020: 1.4, 2021: 2.0, 2022: 3.0, 2023: 4.2, 2024: 4.6, 2025: 4.8, 2026: 4.7}


def pv_flat(rent, year, n):
    d = 1.10 * AFR_LT.get(int(year), 4.0) / 100
    return rent * (1 - (1 + d) ** -n) / d, d


syn = []
k = {"air_rights": 0, "ground_lease": 0}
parents = R[R.comp_usable]
for _, r in parents.iterrows():
    s = r.structure
    program = r.fit_weight <= 0.25
    for rep in range(2):
        k[s] += 1
        y_date = r.deal_date + timedelta(days=int(RNG.normal(0, 420)))
        y_date = min(max(y_date, pd.Timestamp("2016-01-04")), pd.Timestamp("2026-11-13"))
        nta = pick_nta(r.nta_code, s)
        sf_draw = None
        if s == "air_rights" and r.rights_sf == r.rights_sf and r.rights_sf:
            sf_draw = float(round(min(max(r.rights_sf * math.exp(RNG.normal(0, 0.45)), 500), 300000), -1))
        lot = pick_lot(s, nta, sf_draw)
        if lot is None:
            continue
        rec = {k2: None for k2 in R.columns}
        rec.update(lot_fields(lot.rename(lot.bbl), "direct"))
        rec.update({"comp_id": f"SYN-{'AR' if s == 'air_rights' else 'GL'}-{k[s]:04d}", "structure": s, "is_synthetic": True,
                    "synthetic_parent_id": r.comp_id, "source": "synthetic_v2", "deal_date": y_date, "deal_year": y_date.year,
                    "borough_name": "Manhattan", "all_bbls": lot.bbl, "lots_in_deal": 1, "tier": r.tier, "review": "synthetic",
                    "doc_type": r.doc_type, "decision": "synthetic", "fit_weight": 1.0 if not program else 0.5,
                    "notes": "synthetic; modeled on " + r.comp_id})
        sv = EST[s]; n_new = rec["nta_code"]
        surface = sv["est"].get(n_new, math.log(sv["prior"])) + FIELD[s].get(n_new, 0.0)
        w = 0.0 if program else (ANCHOR["same"] if n_new == r.nta_code else ANCHOR["adjacent"] if n_new in adj.get(r.nta_code, ()) else ANCHOR["far"])
        center = w * math.log(r.ratio_to_fee_surface) + (1 - w) * surface
        ratio = math.exp(center + RNG.normal(0, sv["resid_sd"] * 0.9))
        fee_ps = fee_surface(n_new, y_date.year) * math.exp(RNG.normal(0, 0.10))
        if s == "air_rights":
            if r.rights_sf_source == "derived_all_unused_max_lot" and lot.unused_bsf and lot.unused_bsf > 500:
                sf, src = float(round(lot.unused_bsf)), "derived_all_unused_max_lot"
            else:
                sf, src = sf_draw or float(round(min(lot.unused_bsf or 5000, 30000))), "stated"
            mech = "Zoning lot merger / ZLDA (ZR 12-10)" if program else r.transfer_mechanism
            rec.update({"rights_sf_stated": sf if src == "stated" else None, "rights_sf": sf, "rights_sf_source": src,
                        "all_rights_language": bool(r.all_rights_language), "transfer_mechanism": mech,
                        "granting_lot_unused_bsf_est": lot.unused_bsf, "zr_sections": "" if program else r.zr_sections,
                        "price": round(ratio * fee_ps * sf, -3)})
        else:
            land = fee_ps * float(lot.bsf)
            rent = round(ratio * land, -2)
            n_yrs = int(max(30, (r.pv_term_years if r.pv_term_years == r.pv_term_years and r.pv_term_years else 99) + RNG.integers(-5, 6)))
            pv, d = pv_flat(rent, y_date.year, n_yrs)
            rec.update({"lease_event": "new/memorandum" if program else r.lease_event, "gl_class": r.gl_class,
                        "leased_premises": "entire lot", "term_years_stated": n_yrs, "ninety_nine_year_language": n_yrs >= 95,
                        "expiration_year": y_date.year + n_yrs, "years_remaining_at_deal": n_yrs, "purchase_option": bool(r.purchase_option),
                        "implied_yr1_rent_flat": rent, "implied_yr1_rent_2pct_bumps": None, "pv_term_years": n_yrs,
                        "pv_discount_rate_assumed": round(d, 4), "price": round(pv, -3)})
        syn.append(rec)

Y = pd.DataFrame(syn)
Y["deal_date"] = pd.to_datetime(Y.deal_date)
Y = metrics(Y)
# 2026-11-23: synthetic comps are off. The generator above still runs (it feeds Generation_QA as a what-if), but no synthetic
# row is written to the outputs or the database. Set LOTWISE_SYNTHETIC=1 to put them back.
import os
if os.environ.get("LOTWISE_SYNTHETIC") != "1":
    Y = Y.iloc[0:0]
ALL = pd.concat([R, Y], ignore_index=True)
ALL["nta_name"] = ALL.nta_code.map(lambda c: nta_meta.get(c, {}).get("nta_name"))
R_EX["nta_name"] = R_EX.nta_code.map(lambda c: nta_meta.get(c, {}).get("nta_name"))

nb = {}
bbls = sorted(set(ALL.primary_bbl.dropna()) | set(R_EX.primary_bbl.dropna()))
for i in range(0, len(bbls), 80):
    ch = ",".join(f"'{b}'" for b in bbls[i:i + 80])
    for row in soql("w9ak-ipjd", {"$select": "bbl,job_type,count(*) as n", "$where": f"bbl in({ch})", "$group": "bbl,job_type", "$limit": 5000}):
        if row.get("job_type") in ("New Building", "ALT-CO - New Building with Existing Elements to Remain"):
            nb[row["bbl"]] = nb.get(row["bbl"], 0) + int(row["n"])
for df_ in (ALL, R_EX):
    df_["dob_nb_filings"] = df_.primary_bbl.map(lambda b: nb.get(b, 0))
    df_["deal_date"] = pd.to_datetime(df_.deal_date).dt.strftime("%Y-%m-%d")
ALL["sale_id"] = ALL.comp_id
ALL["verified"] = ~ALL.is_synthetic

# ---------------------------------------------------------------- 7. QA + summaries
def morans_i(vals: dict):
    xs = {c: v for c, v in vals.items() if v == v}
    cs = list(xs); m = np.mean(list(xs.values())); n = len(cs)
    num = den = 0.0; W = 0
    for a in cs:
        den += (xs[a] - m) ** 2
        for b2 in adj[a]:
            if b2 in xs:
                num += (xs[a] - m) * (xs[b2] - m); W += 1
    return round((n / W) * (num / den), 3) if W and den else None


nta_rows = []
for c in codes:
    row = {"nta_code": c, "nta_name": nta_meta[c]["nta_name"], "nta_type": nta_meta[c]["nta_type"],
           "adjacent_ntas": ";".join(sorted(adj[c])), "fee_surface_ppbsf_2025": round(fee_surface(c, 2025), 2),
           "fee_sales_observed": len(fee_obs.get(c, []))}
    for s, tag, lab in (("air_rights", "ar", "share_of_land"), ("ground_lease", "gl", "rent_pct_of_land")):
        d = ALL[(ALL.structure == s) & (ALL.nta_code == c)]
        u = d[d.comp_usable]; ur = u[~u.is_synthetic]
        row.update({f"{tag}_real_kept": int((~d.is_synthetic).sum()), f"{tag}_synthetic": int(d.is_synthetic.sum()),
                    f"{tag}_real_excluded": int(((R_EX.structure == s) & (R_EX.nta_code == c)).sum()),
                    f"{tag}_real_median_{lab}": round(float(ur.ratio_to_fee_surface.median()), 4) if len(ur) else None,
                    f"{tag}_prelim_nta_{lab}": round(math.exp(EST[s]["est"][c]), 4),
                    f"{tag}_broker_prior": PRIOR[s]})
    nta_rows.append(row)
NTA = pd.DataFrame(nta_rows)
qa = {}
for s, tag in (("air_rights", "ar"), ("ground_lease", "gl")):
    for lab, df in (("real", ALL[(ALL.structure == s) & ~ALL.is_synthetic]), ("synthetic", ALL[(ALL.structure == s) & ALL.is_synthetic]), ("all", ALL[ALL.structure == s])):
        u = df[df.comp_usable]
        lr = np.log(u.ratio_to_fee_surface.astype(float))
        qa[f"{tag}_{lab}"] = {"records": len(df), "usable": len(u),
                              "median_comp_metric_per_bsf": round(float(u.comp_metric_per_bsf.median()), 2) if len(u) else None,
                              "median_ratio_to_fee_surface": round(float(u.ratio_to_fee_surface.median()), 4) if len(u) else None,
                              "p25_ratio": round(float(u.ratio_to_fee_surface.quantile(.25)), 4) if len(u) else None,
                              "p75_ratio": round(float(u.ratio_to_fee_surface.quantile(.75)), 4) if len(u) else None,
                              "sd_log_ratio": round(float(lr.std()), 3) if len(u) else None,
                              "ntas_covered": int(df.nta_code.nunique()),
                              "morans_i_nta_log_ratio": morans_i(lr.groupby(u.nta_code).mean().to_dict()) if len(u) else None}
json.dump({"field": FIELD, "qa": qa, "est": {s: {k2: v for k2, v in d.items() if k2 != "est"} for s, d in EST.items()},
           "prior": PRIOR, "k_prior": K_PRIOR, "lam_nbr": LAM_NBR, "anchor": ANCHOR, "field_sd": FIELD_SD,
           "fee_var": fee_var, "year_idx": YEAR_IDX}, open(f"{S}/work/structure_qa.json", "w"), indent=1, default=str)
ALL.to_pickle(f"{S}/work/structure_all.pkl"); NTA.to_pickle(f"{S}/work/structure_nta.pkl"); R_EX.to_pickle(f"{S}/work/structure_excluded.pkl")
json.dump({c: sorted(v) for c, v in adj.items()}, open(f"{S}/work/nta_adj.json", "w"))
print(json.dumps(qa, indent=1, default=str))
print(json.dumps({s: {k2: v for k2, v in d.items() if k2 != "est"} for s, d in EST.items()}, indent=1))
