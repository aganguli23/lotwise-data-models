"""Build the lot-profile reference tables, the factor vocabulary, a profile for every comp lot, and the PCA.
Run with the training venv (numpy), from api/:

  LOTWISE_DATABASE_URL=postgresql:///lotwise ../models/.venv/bin/python ../pipelines/lot_profiles.py [--refresh]

Steps: refs (full PLUTO -> ref_grid + vocab, Facilities Database + subway -> ref_points, E-designations -> ref_edesig,
NYPD felonies -> ref_precinct_crime, Census ACS 5-year -> ref_acs_tract) -> profiles (every dev_site_sales and
structure_comps lot) -> PCA (standardize, keep components up to 90% of variance) -> model_store/lot_pca.json."""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lotwise import db  # noqa: E402
from lotwise import lot_profile as LP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).resolve().parent / ".cache"
ENV = {}
for line in (open(ROOT / ".env") if (ROOT / ".env").exists() else []):   # optional: copy .env.example to .env
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        ENV[k.strip()] = v.strip().strip('"').strip("'")
http = httpx.Client(timeout=300, headers={"X-App-Token": ENV.get("SOCRATA_APP_TOKEN", "")})
NYC = "https://data.cityofnewyork.us/resource"
FAC_KIND = {"SCHOOLS (K-12)": "schools", "HEALTH CARE": "health_care", "PARKS AND PLAZAS": "parks", "LIBRARIES": "libraries",
            "HIGHER EDUCATION": "higher_ed", "CULTURAL INSTITUTIONS": "cultural", "TRANSPORTATION": "transportation",
            "SOLID WASTE": "solid_waste", "WATER AND WASTEWATER": "water_wastewater", "JUSTICE AND CORRECTIONS": "justice",
            "DAY CARE AND PRE-KINDERGARTEN": "day_care", "HUMAN SERVICES": "human_services", "EMERGENCY SERVICES": "emergency"}
ACS = {  # name: (numerator vars, denominator vars or None)
    "median_hh_income": (["B19013_001E"], None), "per_capita_income": (["B19301_001E"], None),
    "median_gross_rent": (["B25064_001E"], None), "median_home_value": (["B25077_001E"], None),
    "median_age": (["B01002_001E"], None), "median_year_built": (["B25035_001E"], None), "avg_hh_size": (["B25010_001E"], None),
    "population": (["B01003_001E"], None), "housing_units": (["B25001_001E"], None),
    "renter_share": (["B25003_003E"], ["B25003_001E"]), "vacancy_rate": (["B25002_003E"], ["B25002_001E"]),
    "bachelors_plus": (["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"], ["B15003_001E"]),
    "poverty_rate": (["B17001_002E"], ["B17001_001E"]), "foreign_born": (["B05002_013E"], ["B05002_001E"]),
    "transit_commute": (["B08301_010E"], ["B08301_001E"]), "walk_commute": (["B08301_019E"], ["B08301_001E"]),
    "unemployment": (["B23025_005E"], ["B23025_003E"]), "units_20plus": (["B25024_008E", "B25024_009E"], ["B25024_001E"]),
    "rent_burden_50": (["B25070_010E"], ["B25070_001E"]), "under_18": (["B09001_001E"], ["B01003_001E"]),
    "no_vehicle": (["B08201_002E"], ["B08201_001E"]), "built_2010_plus": (["B25034_002E", "B25034_003E"], ["B25034_001E"]),
}


def pull(ds, params, name, refresh, page=50000):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{name}.json"
    if f.exists() and not refresh:
        return json.load(open(f))
    out, off = [], 0
    while True:
        rows = http.get(f"{NYC}/{ds}.json", params={**params, "$limit": page, "$offset": off, "$order": ":id"}).raise_for_status().json()
        out += rows
        print(f"    {name}: {len(out)}", flush=True)
        if len(rows) < page or "$group" in params:
            break
        off += page
    json.dump(out, open(f, "w"))
    return out


def _truncate(table: str):
    with db.conn() as cx:
        cx.execute(f"TRUNCATE {table}")


def f_(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def build_refs(refresh: bool) -> dict:
    vocab = {}
    print("full PLUTO for context grid + vocabulary ...", flush=True)
    pl = pull("64uk-42ks", {"$select": "bbl,latitude,longitude,landuse,numfloors,yearbuilt,unitsres,builtfar,assessland,lotarea,"
                                       "policeprct,zonedist1,overlay1,spdist1,cd,transitzone,bct2020"}, "pluto_full", refresh)
    cells = defaultdict(lambda: defaultdict(float))
    prec_area, tract_area = defaultdict(float), defaultdict(float)
    zc, oc, sc, cdc, tz = Counter(), Counter(), Counter(), Counter(), Counter()
    for r in pl:
        lat, lon = f_(r.get("latitude")), f_(r.get("longitude"))
        area = f_(r.get("lotarea")) or 0
        if r.get("policeprct"):
            prec_area[str(r["policeprct"])] += area
        if r.get("bct2020"):
            tract_area[str(r["bct2020"])] += area
        zc[str(r.get("zonedist1") or "").upper()] += 1
        oc[str(r.get("overlay1") or "").upper()] += 1
        sc[str(r.get("spdist1") or "").upper()] += 1
        cdc[str(r.get("cd") or "")] += 1
        tz[str(r.get("transitzone") or "").upper()] += 1
        if lat is None or lon is None:
            continue
        c = cells[LP.cell_of(lat, lon)]
        c["lots"] += 1
        lu = str(r.get("landuse") or "").zfill(2)
        for code in ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"):
            c[f"lu_{code}"] += 1.0 if lu == code else 0.0
        fl = f_(r.get("numfloors")) or 0
        c["floors"] += fl
        c["highrise"] += 1.0 if fl >= 10 else 0.0
        yb = f_(r.get("yearbuilt")) or 0
        c["new_2010"] += 1.0 if yb >= 2010 else 0.0
        c["pre_1940"] += 1.0 if 0 < yb < 1940 else 0.0
        c["units_per_10k_sf"] += (f_(r.get("unitsres")) or 0) / max(area, 1) * 10000
        c["built_far"] += f_(r.get("builtfar")) or 0
        c["assess_land_psf"] += (f_(r.get("assessland")) or 0) / max(area, 1)
    print(f"  {len(pl)} lots -> {len(cells)} cells", flush=True)
    _truncate("ref_grid")
    grid_keys = set()
    with db.conn() as cx:
        with cx.cursor() as cur:
            rows = []
            for cell, c in cells.items():
                n = c["lots"]
                st = {"lots": n, **{k: round(v / n, 4) for k, v in c.items() if k != "lots"}}
                grid_keys |= {f"ctx_{k}" for k in st if k != "lots"}
                rows.append((cell, db.J(st)))
            cur.executemany("INSERT INTO ref_grid (cell, stats) VALUES (%s, %s)", rows)
    vocab["grid_keys"] = sorted(grid_keys | {"ctx_lots"})
    vocab["zone"] = [z for z, n in zc.most_common() if z and n >= 150][:90]
    vocab["overlay"] = [z for z, n in oc.most_common() if z][:12]
    vocab["special"] = [z for z, n in sc.most_common() if z and n >= 30][:40]
    vocab["cd"] = sorted([z for z, n in cdc.items() if z and n >= 200])
    vocab["transitzone"] = [z for z, n in tz.most_common() if z][:8]

    print("facilities + subway -> ref_points ...", flush=True)
    fac = pull("ji82-xba5", {"$select": "facgroup,latitude,longitude"}, "facilities", refresh)
    pts = [(FAC_KIND[r["facgroup"]], f_(r.get("latitude")), f_(r.get("longitude"))) for r in fac
           if r.get("facgroup") in FAC_KIND and f_(r.get("latitude")) and f_(r.get("longitude"))]
    pts += [("subway", r["lat"], r["lon"]) for r in db.all("SELECT lat, lon FROM subway_stations")]
    _truncate("ref_points")
    with db.conn() as cx:
        with cx.cursor() as cur:
            cur.executemany("INSERT INTO ref_points (kind, lat, lon) VALUES (%s, %s, %s)", pts)
    print(f"  {len(pts)} points", flush=True)

    print("E-designations ...", flush=True)
    ed = pull("hxm3-23vy", {"$select": "bbl,hazmat_code,air_code,noise_code"}, "edesig", refresh)
    agg = defaultdict(lambda: [False, False, False])
    for r in ed:
        b = str(r.get("bbl") or "").split(".")[0]
        if len(b) == 10:
            for i, k in enumerate(("hazmat_code", "air_code", "noise_code")):
                agg[b][i] |= str(r.get(k)).lower() == "true"
    _truncate("ref_edesig")
    with db.conn() as cx:
        with cx.cursor() as cur:
            cur.executemany("INSERT INTO ref_edesig (bbl, hazmat, air, noise) VALUES (%s,%s,%s,%s)", [(b, *v) for b, v in agg.items()])

    print("NYPD felonies by precinct ...", flush=True)
    year = 2025
    cr = http.get(f"{NYC}/qgea-i56i.json", params={"$select": "addr_pct_cd, count(*) as n", "$group": "addr_pct_cd",
                                                   "$where": f"law_cat_cd='FELONY' AND cmplnt_fr_dt >= '{year}-01-01T00:00:00' AND cmplnt_fr_dt < '{year + 1}-01-01T00:00:00'"}).json()
    if not cr or sum(int(r["n"]) for r in cr) < 10000:
        year = 2024
        cr = http.get(f"{NYC}/qgea-i56i.json", params={"$select": "addr_pct_cd, count(*) as n", "$group": "addr_pct_cd",
                                                       "$where": f"law_cat_cd='FELONY' AND cmplnt_fr_dt >= '{year}-01-01T00:00:00' AND cmplnt_fr_dt < '{year + 1}-01-01T00:00:00'"}).json()
    _truncate("ref_precinct_crime")
    for r in cr:
        p = str(r.get("addr_pct_cd") or "")
        km2 = prec_area.get(p, 0) / 10.7639 / 1e6
        if p and km2 > 0.05:
            db.run("INSERT INTO ref_precinct_crime (precinct, felonies, km2, felonies_per_km2, year) VALUES (%s,%s,%s,%s,%s) RETURNING 1",
                   (p, int(r["n"]), round(km2, 3), round(int(r["n"]) / km2, 1), year))
    print(f"  {len(cr)} precincts ({year})", flush=True)

    key = ENV.get("CENSUS_API_KEY")
    vocab["acs_keys"] = []
    if key:
        print("Census ACS 2023 5-year by tract ...", flush=True)
        allvars = sorted({v for num, den in ACS.values() for v in num + (den or [])})
        data = {}
        for county, boro in (("061", "1"), ("005", "2"), ("047", "3"), ("081", "4"), ("085", "5")):
            for i in range(0, len(allvars), 45):
                chunk = allvars[i:i + 45]
                res = http.get("https://api.census.gov/data/2023/acs/acs5",
                               params={"get": ",".join(chunk), "for": "tract:*", "in": ["state:36", f"county:{county}"], "key": key}).json()
                head = res[0]
                for row in res[1:]:
                    t = boro + row[head.index("tract")]
                    for v in chunk:
                        x = f_(row[head.index(v)])
                        data.setdefault(t, {})[v] = x if x is not None and x > -1e8 else None
        _truncate("ref_acs_tract")
        for t, vs in data.items():
            out = {}
            for name, (num, den) in ACS.items():
                n = [vs.get(v) for v in num]
                if any(x is None for x in n):
                    continue
                if den:
                    d = sum(vs.get(v) or 0 for v in den)
                    if d > 0:
                        out[name] = round(sum(n) / d, 4)
                else:
                    out[name] = sum(n)
            area_km2 = tract_area.get(t, 0) / 10.7639 / 1e6
            if out.get("population") and area_km2 > 0.01:
                out["pop_density_km2"] = round(out["population"] / area_km2, 1)
            db.run("INSERT INTO ref_acs_tract (tract, vars) VALUES (%s, %s) RETURNING 1", (t, db.J(out)))
        vocab["acs_keys"] = sorted(list(ACS) + ["pop_density_km2"])
        print(f"  {len(data)} tracts", flush=True)
    return vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--skip-refs", action="store_true")
    ap.add_argument("--variance", type=float, default=0.90)
    a = ap.parse_args()
    db.pool.open()
    if not a.skip_refs:
        vocab = build_refs(a.refresh)
        LP.VOCAB_PATH.write_text(json.dumps(vocab))
        LP.vocab.cache_clear()
    print("profiles for every comp lot ...", flush=True)
    bbls = sorted({r["b"] for r in db.all("SELECT primary_bbl b FROM dev_site_sales WHERE primary_bbl IS NOT NULL")}
                  | {r["b"] for r in db.all("SELECT bbl b FROM structure_comps WHERE bbl IS NOT NULL")})
    cache = CACHE / "pluto_profile_rows.json"
    rows = json.load(open(cache)) if cache.exists() and not a.refresh else {}
    todo = [b for b in bbls if b not in rows]
    for i in range(0, len(todo), 150):
        chunk = todo[i:i + 150]
        for p in http.get(f"{NYC}/64uk-42ks.json", params={"$select": LP.PLUTO_FIELDS, "$where": "bbl in(" + ",".join(f"'{b}'" for b in chunk) + ")",
                                                          "$limit": 5000}).raise_for_status().json():
            rows[str(p["bbl"]).split(".")[0]] = p
        for b in chunk:
            rows.setdefault(b, None)
        if i % 3000 == 0:
            print(f"    pluto rows {i + len(chunk)}/{len(todo)}", flush=True)
            json.dump(rows, open(cache, "w"))
    json.dump(rows, open(cache, "w"))
    # fix the column order from one full profile, then write it into the vocabulary
    sample = next(p for p in rows.values() if p)
    vocab = LP.vocab()
    vocab["columns"] = sorted(LP.profile(sample).keys())
    LP.VOCAB_PATH.write_text(json.dumps(vocab))
    LP.vocab.cache_clear()
    cols = LP.columns()
    X, keys = [], []
    for n, (b, p) in enumerate(rows.items()):
        if not p:
            continue
        X.append(LP.vector(p))
        keys.append(b)
        if n % 2000 == 0:
            print(f"    profiled {n}/{len(rows)}", flush=True)
    X = np.array(X, dtype=float)
    print(f"  {X.shape[0]} lots x {X.shape[1]} factors", flush=True)
    # PCA: standardize (skewed counts/areas are log1p'd first), SVD, keep components to the variance target (max 60)
    logcols = [i for i, c in enumerate(cols) if any(t in c for t in ("lot_area", "lot_front", "lot_depth", "assess", "units_per",
                                                                      "nearest_m", "_n500", "_n1k", "population", "housing_units",
                                                                      "income", "value", "rent", "crime", "pop_density", "ctx_lots", "easements"))]
    Xt = X.copy()
    Xt[:, logcols] = np.log1p(np.clip(Xt[:, logcols], 0, None))
    mean, std = Xt.mean(0), Xt.std(0)
    std[std < 1e-9] = 1.0
    Z = (Xt - mean) / std
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    k = int(min(60, np.searchsorted(np.cumsum(ev), a.variance) + 1))
    comps = Vt[:k]
    P = Z @ comps.T
    model = {"version": "lot-pca-v1", "columns": cols, "log_columns": [cols[i] for i in logcols], "mean": mean.tolist(),
             "std": std.tolist(), "components": comps.tolist(), "explained": ev[:k].tolist(), "k": k, "n_lots": int(X.shape[0])}
    (LP.VOCAB_PATH.parent / "lot_pca.json").write_text(json.dumps(model))
    with db.conn() as cx:
        with cx.cursor() as cur:
            cur.execute("TRUNCATE lot_profiles")
            cur.executemany("INSERT INTO lot_profiles (bbl, vec, pcs, version) VALUES (%s, %s, %s, 'lot-pca-v1')",
                            [(b, [float(x) for x in X[i]], [float(x) for x in P[i]]) for i, b in enumerate(keys)])
    top = sorted(zip(cols, np.abs(comps[0])), key=lambda t: -t[1])[:8]
    print(json.dumps({"lots": int(X.shape[0]), "factors": int(X.shape[1]), "components_kept": k,
                      "variance_kept": round(float(np.cumsum(ev)[k - 1]), 3), "pc1_top_loadings": [c for c, _ in top]}, indent=1))


if __name__ == "__main__":
    main()
