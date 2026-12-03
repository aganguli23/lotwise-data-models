"""Lot profile: a few hundred numeric factors describing a tax lot, for the comp picker (PCA + ranker).

One function, used both offline (pipelines/lot_profiles.py builds profiles for every comp) and live (the seller's lot),
so training and serving always see the same columns. Categorical values are one-hot encoded against a fixed vocabulary
(model_store/profile_vocab.json, written by the pipeline).

PLUTO describes each lot as it is TODAY. Fields that change when a site is built on (floor area, floors, year built, units,
building class, land use) would leak the future for a comp that sold before it was developed, so they are left out.
Surrounding-area context uses everyone else's lots, where that effect is small.

Reference tables (built by pipelines/lot_profiles.py, shipped with the database):
  ref_grid            200 m cells: land-use mix, heights, ages, density, assessed land value around each lot (3x3 cells)
  ref_points          city facilities by kind + subway stations (nearest distance, counts within 500 m and 1 km)
  ref_precinct_crime  felonies per km2 by police precinct (last full year)
  ref_edesig          E-designations (hazmat / air / noise) by BBL
  ref_acs_tract       Census ACS 5-year by 2020 tract (when CENSUS_API_KEY is set)"""
import json
import math
from functools import lru_cache
from pathlib import Path

from . import db
from .property_lookup import haversine_m

VOCAB_PATH = Path(__file__).resolve().parent / "model_store" / "profile_vocab.json"
CELL = 0.0018           # ~200 m in latitude
JOB_CENTERS = {"midtown": (40.7549, -73.9840), "fidi": (40.7075, -74.0113), "dt_brooklyn": (40.6928, -73.9903),
               "lic": (40.7447, -73.9485), "jamaica": (40.7027, -73.7890), "flushing": (40.7590, -73.8303),
               "bronx_hub": (40.8186, -73.9268)}
POINT_KINDS = ["subway", "schools", "health_care", "parks", "libraries", "higher_ed", "cultural", "transportation",
               "solid_waste", "water_wastewater", "justice", "day_care", "human_services", "emergency"]
# PLUTO fields the profile reads (also what property_lookup must fetch for a live subject)
PLUTO_FIELDS = ("bbl,borocode,cd,ct2010,bct2020,council,schooldist,policeprct,zipcode,zonedist1,zonedist2,zonedist3,zonedist4,"
                "overlay1,overlay2,spdist1,spdist2,spdist3,ltdheight,splitzone,easements,ownertype,lotarea,lotfront,lotdepth,"
                "irrlotcode,lottype,assessland,histdist,landmark,residfar,commfar,facilfar,affresfar,mnffar,edesignum,"
                "firm07_flag,pfirm15_flag,mih_opt1,mih_opt2,mih_opt3,mih_opt4,transitzone,latitude,longitude,xcoord,ycoord")


def _f(v, d=0.0):
    try:
        return float(v) if v not in (None, "") else d
    except (TypeError, ValueError):
        return d


@lru_cache(maxsize=1)
def vocab() -> dict:
    return json.loads(VOCAB_PATH.read_text()) if VOCAB_PATH.exists() else {}


def _onehot(prefix: str, value, choices: list[str]) -> dict:
    v = str(value or "").strip().upper()
    out = {f"{prefix}={c}": 1.0 if v == c else 0.0 for c in choices}
    out[f"{prefix}=other"] = 1.0 if v and v not in choices else 0.0
    return out


def _res_eq_rank(z: str | None) -> float:
    """R1 ... R10 order of the residential (or equivalent) district, 0 if none."""
    import re
    m = re.search(r"R(\d+)", str(z or "").upper())
    return float(m.group(1)) if m else 0.0


def cell_of(lat: float, lon: float) -> str:
    return f"{round(lat / CELL)}:{round(lon / (CELL * 1.32))}"


def _grid(lat, lon) -> dict:
    gy, gx = round(lat / CELL), round(lon / (CELL * 1.32))
    keys = [f"{gy + dy}:{gx + dx}" for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    rows = db.all("SELECT stats FROM ref_grid WHERE cell = ANY(%s)", (keys,))
    agg = {}
    n = sum(_f(r["stats"].get("lots")) for r in rows)
    if not n:
        return {}
    for r in rows:
        w = _f(r["stats"].get("lots"))
        for k, v in r["stats"].items():
            if k != "lots":
                agg[k] = agg.get(k, 0.0) + _f(v) * w
    out = {f"ctx_{k}": v / n for k, v in agg.items()}
    out["ctx_lots"] = n
    return out


def _points(lat, lon) -> dict:
    rows = db.all("""SELECT kind, lat, lon FROM ref_points WHERE lat BETWEEN %s AND %s AND lon BETWEEN %s AND %s""",
                  (lat - 0.03, lat + 0.03, lon - 0.04, lon + 0.04))
    out = {}
    for k in POINT_KINDS:
        ds = [haversine_m(lat, lon, r["lat"], r["lon"]) for r in rows if r["kind"] == k]
        out[f"pt_{k}_nearest_m"] = min(ds) if ds else 3500.0
        out[f"pt_{k}_n500"] = float(sum(1 for d in ds if d <= 500))
        out[f"pt_{k}_n1k"] = float(sum(1 for d in ds if d <= 1000))
    return out


def profile(p: dict) -> dict[str, float]:
    """p: a PLUTO row (fields in PLUTO_FIELDS). Returns the full, fixed set of numeric factors."""
    V = vocab()
    lat, lon = _f(p.get("latitude")), _f(p.get("longitude"))
    area = _f(p.get("lotarea"))
    z1 = str(p.get("zonedist1") or "").upper()
    f = {
        "lot_area": area, "log_lot_area": math.log(area + 1), "lot_front": _f(p.get("lotfront")), "lot_depth": _f(p.get("lotdepth")),
        "front_to_depth": _f(p.get("lotfront")) / max(_f(p.get("lotdepth")), 1), "irregular": 1.0 if p.get("irrlotcode") == "Y" else 0.0,
        "easements": _f(p.get("easements")), "assess_land_psf": _f(p.get("assessland")) / max(area, 1),
        "resid_far": _f(p.get("residfar")), "comm_far": _f(p.get("commfar")), "facil_far": _f(p.get("facilfar")),
        "aff_res_far": _f(p.get("affresfar")), "mnf_far": _f(p.get("mnffar")),
        "max_far": max(_f(p.get("residfar")), _f(p.get("commfar")), _f(p.get("mnffar"))),
        "res_eq_rank": _res_eq_rank(z1), "split_zone": 1.0 if p.get("splitzone") == "Y" or p.get("zonedist2") else 0.0,
        "n_zones": float(sum(1 for k in ("zonedist1", "zonedist2", "zonedist3", "zonedist4") if p.get(k))),
        "has_overlay": 1.0 if p.get("overlay1") else 0.0, "has_special": 1.0 if p.get("spdist1") else 0.0,
        "limited_height": 1.0 if p.get("ltdheight") else 0.0, "historic_district": 1.0 if p.get("histdist") else 0.0,
        "landmark": 1.0 if p.get("landmark") else 0.0, "e_designation": 1.0 if p.get("edesignum") else 0.0,
        "flood_2007": 1.0 if str(p.get("firm07_flag") or "") == "1" else 0.0,
        "flood_2015": 1.0 if str(p.get("pfirm15_flag") or "") == "1" else 0.0,
        "mih": 1.0 if any(str(p.get(k, "")).lower() == "true" for k in ("mih_opt1", "mih_opt2", "mih_opt3")) else 0.0,
        "mih_workforce": 1.0 if str(p.get("mih_opt4", "")).lower() == "true" else 0.0,
        "public_owner": 1.0 if p.get("ownertype") in ("C", "M", "O", "P", "X") else 0.0,
        "lat": lat, "lon": lon, "xcoord": _f(p.get("xcoord")), "ycoord": _f(p.get("ycoord")),
    }
    for k, (a, b) in JOB_CENTERS.items():
        f[f"km_{k}"] = haversine_m(lat, lon, a, b) / 1000 if lat else 30.0
    f["km_nearest_center"] = min(f[f"km_{k}"] for k in JOB_CENTERS)
    f.update(_onehot("boro", p.get("borocode"), ["1", "2", "3", "4", "5"]))
    f.update(_onehot("family", {"R": "R", "C": "C", "M": "M"}.get(z1[:1], "X") if "/" not in z1 else "MX", ["R", "C", "M", "MX", "X"]))
    f.update(_onehot("zone", z1, V.get("zone", [])))
    f.update(_onehot("overlay", p.get("overlay1"), V.get("overlay", [])))
    f.update(_onehot("special", p.get("spdist1"), V.get("special", [])))
    f.update(_onehot("cd", p.get("cd"), V.get("cd", [])))
    f.update(_onehot("transitzone", p.get("transitzone"), V.get("transitzone", [])))
    f.update(_onehot("lottype", p.get("lottype"), ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]))
    if lat:
        for k, v in _grid(lat, lon).items():
            f[k] = v
        f.update(_points(lat, lon))
    for k in V.get("grid_keys", []):
        f.setdefault(k, 0.0)
    for k in POINT_KINDS:
        f.setdefault(f"pt_{k}_nearest_m", 3500.0)
        f.setdefault(f"pt_{k}_n500", 0.0)
        f.setdefault(f"pt_{k}_n1k", 0.0)
    crime = db.one("SELECT felonies_per_km2 FROM ref_precinct_crime WHERE precinct = %s", (str(p.get("policeprct") or ""),))
    f["crime_felonies_km2"] = _f(crime["felonies_per_km2"]) if crime else 0.0
    ed = db.one("SELECT hazmat, air, noise FROM ref_edesig WHERE bbl = %s", (str(p.get("bbl") or "").split(".")[0],))
    f["e_hazmat"], f["e_air"], f["e_noise"] = ((1.0 if ed["hazmat"] else 0.0), (1.0 if ed["air"] else 0.0),
                                               (1.0 if ed["noise"] else 0.0)) if ed else (0.0, 0.0, 0.0)
    acs = db.one("SELECT vars FROM ref_acs_tract WHERE tract = %s", (str(p.get("bct2020") or ""),)) if p.get("bct2020") else None
    for k in V.get("acs_keys", []):
        f[f"acs_{k}"] = _f((acs or {}).get("vars", {}).get(k)) if acs else 0.0
    return f


def columns() -> list[str]:
    """The fixed, ordered factor list (from the vocabulary)."""
    return vocab().get("columns", [])


def vector(p: dict) -> list[float]:
    prof = profile(p)
    return [float(prof.get(c, 0.0)) for c in columns()]


# ---------------------------------------------------------------- PCA projection (pure Python, live)
PCA_PATH = VOCAB_PATH.parent / "lot_pca.json"


@lru_cache(maxsize=1)
def pca() -> dict:
    return json.loads(PCA_PATH.read_text()) if PCA_PATH.exists() else {}


def pcs(p: dict) -> list[float] | None:
    """Project a PLUTO row onto the lot PCA (same log/standardize steps as the pipeline)."""
    m = pca()
    if not m or not p:
        return None
    prof = profile(p)
    logs = set(m["log_columns"])
    z = []
    for c, mu, sd in zip(m["columns"], m["mean"], m["std"]):
        x = float(prof.get(c, 0.0))
        if c in logs:
            x = math.log1p(max(x, 0.0))
        z.append((x - mu) / sd)
    return [sum(a * b for a, b in zip(row, z)) for row in m["components"]]


def stored_pcs(bbls: list[str]) -> dict[str, list[float]]:
    rows = db.all("SELECT bbl, pcs FROM lot_profiles WHERE bbl = ANY(%s) AND pcs IS NOT NULL", (list(bbls),))
    return {r["bbl"]: list(r["pcs"]) for r in rows}


def stored_factor(bbl: str, name: str) -> float | None:
    """One factor from a stored profile (e.g. lot_front for a structure deal's lot)."""
    cols = columns()
    if name not in cols:
        return None
    row = db.one("SELECT vec[%s] v FROM lot_profiles WHERE bbl = %s", (cols.index(name) + 1, bbl))
    return float(row["v"]) if row and row["v"] is not None else None


def cluster_for(subject: dict, model: dict) -> int | None:
    """Market segment (k-means, simple picker) of a lot: stored for profiled lots, else from its live PLUTO profile."""
    bbl = subject.get("bbl")
    if bbl:
        row = db.one("SELECT cluster FROM lot_profiles WHERE bbl = %s", (bbl,))
        if row and row.get("cluster") is not None:
            return int(row["cluster"])
    if not subject.get("pluto"):
        return None
    prof = profile(subject["pluto"])
    logs = set(model["log_features"])
    z = []
    for f, mu, sd in zip(model["cluster_features"], model["cluster_mean"], model["cluster_std"]):
        x = float(prof.get(f, 0.0))
        z.append(((math.log1p(max(x, 0.0)) if f in logs else x) - mu) / sd)
    d = [sum((a - b) ** 2 for a, b in zip(z, c)) for c in model["centroids"]]
    return int(min(range(len(d)), key=d.__getitem__))
