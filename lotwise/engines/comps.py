"""Comp candidates + pair features. The comp picker (ranker.py) scores these; the valuation uses the top k.

Candidate rules: model-usable development-site sales (complete BSF, not an outlier) that sold BEFORE the valuation
date, within an expanding box around the subject until there are enough candidates."""
import math
from datetime import date

from .. import db
from ..property_lookup import haversine_m

FAMILY = {"R": "Residential", "C": "Commercial", "M": "Manufacturing"}

# Feature order is the contract between the live picker and models/train_simple_picker.py (PAIR picks 13 of these).
# v2 (comp universe v2): + frontage, permit timing, vacant at sale, neighborhood price level, and the lot-profile PCA
# (hundreds of PLUTO / zoning / Census / amenity / context factors compressed; |subject - candidate| per component).
N_PC = 40
FEATURES = ["dist_km", "log_bsf_ratio", "far_diff", "same_family", "same_nta", "years_before", "log_ped_ratio",
            "subway_diff_km", "lots_in_sale", "cand_far", "subject_far", "cand_mih", "subject_mih",
            "log_front_ratio", "permit_lag_years", "cand_vacant", "log_nta_level_ratio", "pca_dist",
            *[f"pc_d{i}" for i in range(N_PC)]]


def zoning_family(code: str | None) -> str:
    code = (code or "").upper()
    if "/" in code:
        return "Mixed use (M/R)"
    return FAMILY.get(code[:1], "Other/Unknown")


def frontage_band(subject: dict, widen: int = 0) -> tuple[float, float]:
    """Comp frontage rule: at least 25 ft and 0.5x-2x the subject's frontage. Each widening step loosens the ratio
    (0.33x-3x, then any frontage over 25 ft). No subject frontage known -> only the 25 ft floor."""
    sf = _f(subject.get("lotfront"))
    if not sf or widen >= 2:
        return 25.0, 1e9
    lo, hi = ((0.5, 2.0), (1 / 3, 3.0))[widen]
    return max(25.0, sf * lo), sf * hi


BOXES = (0.015, 0.03, 0.06)          # search box half-widths in degrees (0.06 is about 5 km)
WIDE_BOXES = (0.12, 0.25)            # last resort only, still the subject's borough
BOROUGHS = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}


def subject_borough(subject: dict) -> str | None:
    b = str(subject.get("bbl") or "")
    return BOROUGHS.get(b[:1]) or subject.get("borough_name")


def candidates(subject: dict, as_of: str | None = None, min_n: int = 30, exclude_bbl: str | None = None,
               years: float | None = None, frontage_widen: int = 0, wide: bool = False, clusters: list[int] | None = None) -> list[dict]:
    """Development-site sales usable as comps on `as_of`: sold before it (and within `years`), with an NB or DM permit
    filed on the lot between the sale and `as_of`, frontage inside the band, not a 3 SD outlier, in the subject's borough.
    The search box grows 0.015 -> 0.03 -> 0.06 degrees (about 5 km) until it holds min_n rows; `wide` (the last resort,
    used only when nothing else reaches 5 comps) lets it grow to 0.12 and 0.25 degrees, still inside the borough."""
    lat, lon = subject["lat"], subject["lon"]
    as_of = as_of or date.today().isoformat()
    months = int(round((years or 100) * 12))
    flo, fhi = frontage_band(subject, frontage_widen)
    rows = []
    boro = subject_borough(subject)
    for box in BOXES + (WIDE_BOXES if wide else ()):
        rows = db.all("""SELECT s.sale_id, s.sale_date, s.nta_code, s.borough_name, s.primary_bbl, s.zonedist1, s.zoning_family,
                                s.sale_price, s.land_sf, s.bsf, s.max_far, s.price_per_bsf, s.mih, s.lots_in_sale, s.lotfront,
                                s.first_permit_date, s.permit_types, s.bldgclass_at_sale,
                                s.subway_dist_m, s.dob_nb_filings, s.lat, s.lon, f.ped_count
                         FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
                         WHERE s.usable_for_model AND NOT s.ppbsf_outlier AND s.lat IS NOT NULL
                           AND s.lat BETWEEN %s AND %s AND s.lon BETWEEN %s AND %s
                           AND s.sale_date < %s::date AND s.sale_date >= %s::date - make_interval(months => %s)
                           AND s.first_permit_date IS NOT NULL AND s.first_permit_date < %s::date
                           AND coalesce(s.lotfront, 0) >= %s AND coalesce(s.lotfront, 0) <= %s
                           AND (%s::text IS NULL OR s.primary_bbl <> %s)
                           AND (%s::text IS NULL OR s.borough_name = %s)
                           AND (%s::int[] IS NULL OR s.cluster = ANY(%s::int[]))""",
                      (lat - box, lat + box, lon - box * 1.3, lon + box * 1.3, as_of, as_of, months, as_of, flo, fhi,
                       exclude_bbl, exclude_bbl, boro, boro, clusters, clusters))
        if len(rows) >= min_n:
            break
    as_of_d = date.fromisoformat(as_of)
    enrich(subject, rows, as_of)
    for r in rows:
        r["features"] = features(subject, r, as_of_d)
        r["distance_km"] = round(r["features"]["dist_km"], 2)
    return rows


def nta_levels(as_of: str, years: float = 2.0) -> dict[str, float]:
    """Median comp $/BSF per NTA over the window before `as_of` (market level, no future data)."""
    rows = db.all("""SELECT nta_code, percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_bsf) med, count(*) n FROM dev_site_sales
                     WHERE usable_for_model AND NOT ppbsf_outlier AND sale_date < %s::date
                       AND sale_date >= %s::date - make_interval(months => %s) AND nta_code IS NOT NULL GROUP BY nta_code""",
                  (as_of, as_of, int(years * 12)))
    return {r["nta_code"]: float(r["med"]) for r in rows if r["n"] >= 3}


def enrich(subject: dict, rows: list[dict], as_of: str):
    """Attach the PCA scores (subject live or from lot_profiles, candidates from lot_profiles) and NTA price levels."""
    from .. import lot_profile as LP
    if "pcs" not in subject:
        subject["pcs"] = LP.stored_pcs([subject.get("bbl")]).get(subject.get("bbl")) if subject.get("bbl") else None
        if subject["pcs"] is None and subject.get("pluto"):
            subject["pcs"] = LP.pcs(subject["pluto"])
    got = LP.stored_pcs([r["primary_bbl"] for r in rows])
    lv = nta_levels(as_of)
    for r in rows:
        r["pcs"] = got.get(r["primary_bbl"])
        r["nta_level"] = lv.get(r.get("nta_code"))
    subject["_nta_level"] = lv.get(subject.get("nta_code"))


def _f(v, default=0.0):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def features(subject: dict, c: dict, as_of: date) -> dict:
    s_bsf, c_bsf = max(_f(subject.get("bsf"), 1), 1), max(_f(c.get("bsf"), 1), 1)
    s_ped = _f((subject.get("ped") or {}).get("count"), 0)
    c_ped = _f(c.get("ped_count"), 0)
    sale_d = c["sale_date"] if isinstance(c["sale_date"], date) else date.fromisoformat(str(c["sale_date"]))
    out = {
        "dist_km": haversine_m(subject["lat"], subject["lon"], c["lat"], c["lon"]) / 1000,
        "log_bsf_ratio": abs(math.log(c_bsf / s_bsf)),
        "far_diff": abs(_f(c.get("max_far")) - _f(subject.get("max_far"))),
        "same_family": 1.0 if zoning_family(subject.get("zonedist1")) == (c.get("zoning_family") or zoning_family(c.get("zonedist1"))) else 0.0,
        "same_nta": 1.0 if subject.get("nta_code") and subject.get("nta_code") == c.get("nta_code") else 0.0,
        "years_before": (as_of - sale_d).days / 365.25,
        "log_ped_ratio": abs(math.log((c_ped + 100) / (s_ped + 100))),
        "subway_diff_km": abs(_f(c.get("subway_dist_m")) - _f(subject.get("subway_dist_m"))) / 1000,
        "lots_in_sale": _f(c.get("lots_in_sale"), 1),
        "cand_far": _f(c.get("max_far")),
        "subject_far": _f(subject.get("max_far")),
        "cand_mih": 1.0 if c.get("mih") == "Y" else 0.0,
        "subject_mih": 1.0 if subject.get("mih") == "Y" else 0.0,
        "log_front_ratio": abs(math.log(max(_f(c.get("lotfront"), 1), 1) / max(_f(subject.get("lotfront"), 1), 1))),
        "permit_lag_years": ((c["first_permit_date"] - sale_d).days / 365.25) if c.get("first_permit_date") else 5.0,
        "cand_vacant": 1.0 if str(c.get("bldgclass_at_sale") or "").startswith("V") else 0.0,
        "log_nta_level_ratio": abs(math.log(c["nta_level"] / subject["_nta_level"])) if c.get("nta_level") and subject.get("_nta_level") else 1.0,
    }
    sp, cp = subject.get("pcs"), c.get("pcs")
    if sp and cp:
        d = [abs(a - b) for a, b in zip(sp, cp)]
        out["pca_dist"] = math.sqrt(sum(x * x for x in d))
        for i in range(N_PC):
            out[f"pc_d{i}"] = d[i] if i < len(d) else 0.0
    else:
        out["pca_dist"] = 99.0
        for i in range(N_PC):
            out[f"pc_d{i}"] = 9.0
    return out


def reason(c: dict) -> str:
    f = c["features"]
    bits = [f"{f['dist_km']:.1f} km away"]
    if f["same_nta"]:
        bits.append("same neighborhood")
    if f["same_family"]:
        bits.append("same zoning family")
    if f["far_diff"] < 0.5:
        bits.append("similar FAR")
    if f["log_bsf_ratio"] < 0.4:
        bits.append("similar buildable size")
    if f["years_before"] < 2:
        bits.append("recent sale")
    if f["log_ped_ratio"] < 0.3 and c.get("ped_count"):
        bits.append("similar foot traffic")
    return ", ".join(bits)
