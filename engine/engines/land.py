"""The comp model behind every land value (rebuilt 2026-12-16). Land $/BSF is the average of 4 to 8 real sales within 1.5 miles, each adjusted for how it differs from the lot. Every number in it is learned from
past sales, in a chain of steps (models/chain/chain.py). What each step may look at was settled in a factor study (docs/, models/chain_study): every input has a study, an assessors' standard or a data test behind it.

  1 fundamentals   3 small CatBoost models. log $/BSF a lot's own facts suggest, from 147 facts (location, districts, size, density, what stands there, city valuation, own last sale). A past sale's score
                   always comes from a model trained on earlier sales, so it never reflects that sale's own price
  2 evidence       CatBoost. How far a sale is likely to land from this lot's true price, judged mostly from its price against its own fundamentals. Shown as an evidence score, 0 to 100
  3 adjustment     the share of the fundamentals gap each sale is moved by. One share for the whole city, learned every year
  4 pick, average  the best 4 to 8 sales are kept: the ones that can be trusted (step 2), are close in fundamentals (step 1), recent and near. They count the same. A bigger difference can never help a sale.
                   Adjusting fixes the error we can estimate, picking recent and nearby sales avoids the error we cannot. Seventeen other comparisons were tried one by one and none improved the value
                   (models/chain_study/step4_round.py)

Two copies of the whole chain run side by side: one learned from the last 3.5 years (adapts fast), one from the last 10.5 (steady). Their scores and adjustments are averaged BEFORE the sales are picked, so the
value is the average of exactly the 4 to 8 adjusted sales shown. The more the copies disagree, the wider the range.

A valuation as of a past date uses the models of its time (model_store/years), so the value history has no hindsight. A retrain is phased in from November to February (blend), so it never shows up as a jump.

Fixed by definition: same borough, at most 1.5 miles and 5 years, frontage over 25 ft, no sale priced far out of line with similar sales, the best 4 sales and up to 8. A lot with fewer than 4 such sales gets no
value: its owner is sent to a professional.

Pure Python: the numbers come from model_store/{land_model.json, years/*.json.gz}, installed by models/chain/ship.py and checked against the training code by models/chain/history_check.py."""
import base64
import bisect
import gzip
import json
import math
import re
from array import array
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from .. import db
from ..property_lookup import haversine_m
from . import comps as C

STORE = Path(__file__).resolve().parents[1] / "model_store"
D0 = date(2000, 1, 1)
NAN = float("nan")
BORO = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
GROUPS = {"C": "walkup", "D": "elevator", "S": "mixed", "V": "vacant", "G": "garage", "E": "industrial", "F": "industrial", "L": "industrial", "K": "retail", "O": "office",
          "M": "institution", "W": "institution", "I": "institution", "H": "hotel", "A": "house", "B": "house"}
SITE_CLASSES = ["vacant", "garage", "industrial", "retail", "mixed", "walkup", "elevator", "office", "institution"]


@lru_cache(maxsize=1)
def model() -> dict:
    return json.loads((STORE / "land_model.json").read_text())


@lru_cache(maxsize=1)
def _years() -> list[int]:
    return sorted(int(f.name.split(".")[0]) for f in (STORE / "years").glob("*.json.gz"))


def _flat(p: dict):
    """A stored CatBoost model as a function of its inputs (arrays written by models/chain/ship.py: pack)."""
    read = lambda t, k: array(t, base64.b64decode(p[k]))  # noqa: E731
    depth, feature, border, leaf = read("B", "depth"), read("B", "feature"), read("f", "border"), read("d", "leaf")

    def run(x: list[float]) -> float:
        total, i, at = 0.0, 0, 0
        for d in depth:
            k = 0
            for j in range(d):
                if x[feature[i + j]] > border[i + j]:
                    k |= 1 << j
            total += leaf[at + k]
            i += d
            at += 1 << d
        return total * p["scale"] + p["bias"]
    return run


@lru_cache(maxsize=16)
def copies(year: int) -> list[dict]:
    """The two copies of the model as of January of a year. Past valuations use the model of their own year, which never saw a later sale. Years after the newest
    stored one use the newest, years before the first one use the first. One small file per year, unpacked to flat arrays when a date needs it (under 1 MB each)."""
    ys = _years()
    year = min(max(year, ys[0]), ys[-1])
    ms = json.loads(gzip.decompress((STORE / "years" / f"{year}.json.gz").read_bytes()))
    return [{**{k: v for k, v in m.items() if not k.endswith("_trees")}, "run_site": [_flat(x) for x in m["site_trees"]], "run_validation": _flat(m["validation_trees"])} for m in ms]


def blend(t: date) -> list[tuple[float, dict]]:
    """[(weight, copy)] that value a site on day t. The model is retrained every October, from what was known by October 3, and phased in 25% a month (2026-12-17, before: a little every day) so a value
    holds for the whole month and never jumps: the new copies count 25% in November, 50% in December, 75% in January and 100% from February 1."""
    y = t.year + (t.month >= 3)                                                                  # the next switch is complete in February of year y
    step = 12 * (t.year - (y - 1)) + t.month - 11                                                # 0 in November, 1 in December, 2 in January, 3 in February, below 0 before November
    new = min(max((step + 1) * 0.25, 0.0), 1.0) if step >= 0 else 0.0
    out = [((1 - new) / 2, m) for m in copies(y - 1)] + [(new / 2, m) for m in copies(y)]
    return [(w, m) for w, m in out if w > 0]


def area(subject: dict) -> int:
    """Which learned offset applies: 0 Manhattan, 1 Brooklyn, 2 the other boroughs."""
    b = BORO.get(str(subject.get("bbl") or "")[:1]) or subject.get("borough") or ""
    return {"Manhattan": 0, "Brooklyn": 1}.get(b, 2)


def num(v, d=0.0) -> float:
    try:
        return float(v) if v not in (None, "") else d
    except (TypeError, ValueError):
        return d


def group(cls) -> str:
    return GROUPS.get(str(cls or " ")[:1].upper(), "other")


def ok(x) -> bool:
    return x is not None and x == x


def foot(lat: float, lon: float) -> float:
    """log foot traffic at the nearest city count spot"""
    return math.log(min(model()["foot_spots"], key=lambda p: (p[0] - lat) ** 2 + ((p[1] - lon) * .758) ** 2)[2] + 100)


def km(a_lat, a_lon, b_lat, b_lon) -> float:
    return math.hypot((b_lat - a_lat) * 111.2, (b_lon - a_lon) * 84.3)


def city_value(assessed: float, cls: str) -> float:
    """The city's market value behind an assessment: 6% of it for small residential classes, 45% for everything else."""
    c = str(cls or "").upper()
    return assessed / (0.06 if c[:1] in ("A", "B") or c[:2] in model()["class_one"] else 0.45)


def lot_facts(rows: list[dict], bsf: float, bsf_qah: float) -> dict:
    """What the model needs to know about the lot(s), from PLUTO rows. Stored with the subject, so later edits and the history reuse it."""
    from .. import lot_profile as LP
    main = max(rows, key=lambda r: num(r.get("lotarea"))) if rows else {}
    cls = main.get("bldgclass")
    gsf = 0.0 if group(cls) == "vacant" else sum(num(r.get("bldgarea")) for r in rows)
    z = LP.raw(main) if main else None
    return {"cls": cls, "gsf": gsf, "city_value": sum(city_value(num(r.get("assesstot")), r.get("bldgclass")) for r in rows), "year_built": num(main.get("yearbuilt")),
            "homes": sum(num(r.get("unitsres")) for r in rows), "land": sum(num(r.get("lotarea")) for r in rows), "lots": max(len(rows), 1),
            "far_up": math.log(max(bsf_qah or 0, bsf) / bsf) if bsf else 0.0, "overlay": 1.0 if main.get("overlay1") else 0.0, "special": 1.0 if main.get("spdist1") else 0.0,
            "assess_land": sum(num(r.get("assessland")) for r in rows),
            "raw": [round(x, 5) for x in z] if z else None, "model": model()["version"]}


def facts_of(subject: dict) -> dict:
    """The stored facts. A subject saved before facts existed gets them from its PLUTO row, one saved under an older model gets a new lot profile."""
    f = subject.get("facts")
    if f and f.get("model") == model()["version"]:
        return f
    from .. import lot_profile as LP, property_lookup as PL
    try:
        row = subject.get("pluto") or (PL.pluto(subject["bbl"]) if subject.get("bbl") else None)
    except Exception:
        row = None
    if not f:
        f = subject["facts"] = lot_facts([row] if row else [], num(subject.get("bsf")), num(subject.get("bsf_qah")))
    else:
        for k, v in lot_facts([row] if row else [], num(subject.get("bsf")), num(subject.get("bsf_qah"))).items():
            f.setdefault(k, v)                                                                    # facts that came in with a later model
        f.pop("pcs", None)
        z = LP.raw(row) if row else None
        f.update(raw=[round(x, 5) for x in z] if z else None, model=model()["version"])
    return f


# ---------------------------------------------------------------- what was known on a date
def _assess_shift(boro: str, t: date) -> float:
    """log change of city values from t to the newest roll, so today's assessment can be read back to an earlier date."""
    xs = model()["assess_index"].get(boro) or []
    past = [v for d, v in xs if d <= t.isoformat()]
    return (xs[-1][1] - (past[-1] if past else xs[0][1])) if xs else 0.0


def building_psf(boro_digit: str, cls: str, lat: float, lon: float, t: date) -> float:
    """Median log price per SF of floor area of the 15 nearest sales of buildings of the same class in the 2 years before t."""
    rows = db.all("""SELECT lpsf FROM building_sales WHERE boro = %s AND cls = %s AND lpsf IS NOT NULL AND d < %s AND d >= %s
                     ORDER BY power((lat - %s) * 111.2, 2) + power((lon - %s) * 84.3, 2) LIMIT 15""", (boro_digit, cls, t, t - timedelta(days=730), lat, lon))
    if len(rows) < 5:
        return NAN
    v = sorted(float(r["lpsf"]) for r in rows)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def last_sale(bbl: str, t: date) -> dict | None:
    return db.one("SELECT d, price FROM building_sales WHERE bbl = %s AND d < %s ORDER BY d DESC, price DESC LIMIT 1", (bbl, t))


@lru_cache(maxsize=512)
def market(boro: str, t: date) -> tuple[dict, float]:
    """({neighborhood: median log $/BSF}, the borough's yearly price trend), from site sales of the 2 years before t already known then.
    The trend compares sales within neighborhoods and is shrunk by its standard error."""
    rows = db.all("""SELECT nta_code n, sale_date d, ln(price_per_bsf)::float8 y FROM dev_site_sales WHERE usable_for_model AND NOT ppbsf_outlier
                       AND borough_name = %s AND sale_date < %s AND sale_date >= %s AND first_permit_date < %s""", (boro, t, t - timedelta(days=730), t))
    by: dict = {}
    for r in rows:
        by.setdefault(r["n"], []).append(((r["d"] - D0).days / 365.25, r["y"]))
    lv = {}
    for n, v in by.items():
        if len(v) >= 3:
            s = sorted(y for _, y in v)
            lv[n] = (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2
    if len(rows) < 30:
        return lv, 0.0
    x, y = [], []
    for v in by.values():
        mx, my = sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)
        x += [a - mx for a, _ in v]
        y += [b - my for _, b in v]
    sxx = sum(a * a for a in x)
    if sxx < 1:
        return lv, 0.0
    m = sum(a * b for a, b in zip(x, y)) / sxx
    se2 = sum((b - m * a) ** 2 for a, b in zip(x, y)) / max(len(rows) - len(by) - 1, 1) / sxx
    return lv, m * 0.0064 / (0.0064 + se2)


def site(subject: dict, t: date) -> dict:
    """The lot's numbers on day t, in the model's units."""
    f, bsf = facts_of(subject), max(num(subject.get("bsf")), 1.0)
    digit = str(subject.get("bbl") or "0")[:1]
    boro = BORO.get(digit) or subject.get("borough") or ""
    cls = group(f.get("cls"))
    asis = NAN                                                     # what the lot is worth with its current building: an owner will not sell for less than that
    if f["gsf"] >= 300 and cls != "vacant":
        asis = building_psf(digit, cls if cls in model()["building_classes"] else "other", subject["lat"], subject["lon"], t) + math.log(f["gsf"] / bsf)
    lv, trend = market(boro, t)
    last = last_sale(str(subject.get("bbl") or ""), t)
    out = {"boro": boro, "nta": subject.get("nta_code"), "zone": subject.get("zonedist1"), "subway": num(subject.get("subway_dist_m")), "foot": foot(subject["lat"], subject["lon"]), "cls": cls, "lbsf": math.log(bsf), "far": num(subject.get("max_far")), "land": math.log(max(f.get("land") or num(subject.get("lotarea")), 1)),
            "front": math.log(max(num(subject.get("lotfront")), 10)), "ratio": min(f["gsf"] / bsf, 4), "asis": asis,
            "city": math.log(f["city_value"] / bsf) - _assess_shift(boro, t) if f["city_value"] > 0 else NAN, "family": subject.get("zoning_family") or C.zoning_family(subject.get("zonedist1")),
            "level": lv.get(subject.get("nta_code"), NAN), "levels": lv, "trend": trend, "last": math.log(float(last["price"]) / bsf) if last else NAN, "last_years": (t - last["d"]).days / 365.25 if last else NAN, "f": f}
    out["funds"] = fundamentals(subject, out, t)                      # one per copy of the model
    out["fundamentals"] = sum(w * h for (w, _), h in zip(blend(t), out["funds"]))
    return out


# ---------------------------------------------------------------- the comp pool
def pool(subject: dict, t: date, exclude_bbl: str | None = None, exclude_ids=()) -> list[dict]:
    """Every sale that may be a comp: same borough, within 1.5 miles and 5 years, sold and permitted before t, not priced out of line with similar sales. The model picks among them."""
    cap, lat, lon = model()["limit_km"], subject["lat"], subject["lon"]
    rows = db.all(f"""SELECT sale_id, sale_date, nta_code, borough_name, primary_bbl, zonedist1, zoning_family, sale_price, land_sf, bsf, max_far, price_per_bsf,
                            lots_in_sale, lotfront::float8 lotfront, first_permit_date, permit_types, bldgclass_at_sale, subway_dist_m, lat, lon, l_city, l_fund, {", ".join(m["fund"] for m in model()["models"] if m["fund"] != "l_fund")}, built_ratio, l_own, own_years, homes, l_site
                     FROM dev_site_sales WHERE usable_for_model AND NOT ppbsf_outlier AND NOT coalesce(odd_price, false) AND borough_name = %s AND lat BETWEEN %s AND %s AND lon BETWEEN %s AND %s
                       AND sale_date < %s AND sale_date >= %s AND first_permit_date < %s AND coalesce(lotfront, 0) >= 25 AND NOT (sale_id = ANY(%s))
                       AND primary_bbl IS DISTINCT FROM %s""",
                  (BORO.get(str(subject.get("bbl") or "")[:1]) or subject.get("borough"), lat - cap / 111.2, lat + cap / 111.2, lon - cap / 84.3, lon + cap / 84.3,
                   t, t - timedelta(days=1826), t, list(exclude_ids), exclude_bbl or ""))
    for r in rows:
        r["km"] = km(lat, lon, r["lat"], r["lon"])
    return [r for r in rows if r["km"] <= cap]


# ---------------------------------------------------------------- weights and adjustments
def _gap(a, b, missing: float, missing_one: float | None = None) -> float:
    a, b = (NAN if v is None else float(v) for v in (a, b))
    return abs(a - b) if ok(a) and ok(b) else (missing if missing_one is None or ok(a) == ok(b) else missing_one)


GAP = {  # (site, its numbers, comp, date) -> gap. Missing values get the same fixed stand-ins as in training
    "dist_km": lambda q, s, c, t: km(q["lat"], q["lon"], c["lat"], c["lon"]),
    "years_before": lambda q, s, c, t: (t - c["sale_date"]).days / 365.25,
    "size_gap": lambda q, s, c, t: abs(math.log(max(num(c.get("bsf")), 1)) - s["lbsf"]),
    "land_gap": lambda q, s, c, t: abs(math.log(max(num(c.get("land_sf")), 1)) - s["land"]),
    "front_gap": lambda q, s, c, t: abs(math.log(max(num(c.get("lotfront")), 10)) - s["front"]),
    "far_gap": lambda q, s, c, t: abs(num(c.get("max_far")) - s["far"]),
    "same_nta": lambda q, s, c, t: float(c.get("nta_code") == s["nta"]),
    "same_family": lambda q, s, c, t: float((c.get("zoning_family") or C.zoning_family(c.get("zonedist1"))) == s["family"]),
    "same_zone": lambda q, s, c, t: float(c.get("zonedist1") == s["zone"]),
    "price_level_gap": lambda q, s, c, t: _gap(s["levels"].get(c.get("nta_code")), s["level"], 0.5),
    "subway_gap": lambda q, s, c, t: abs(num(c.get("subway_dist_m")) - s["subway"]) / 1000,
    "foot_gap": lambda q, s, c, t: abs(foot(c["lat"], c["lon"]) - s["foot"]),
    "permit_lag": lambda q, s, c, t: max((c["first_permit_date"] - c["sale_date"]).days, 0) / 365.25 if c.get("first_permit_date") else 0.5,
    "lots_in_sale": lambda q, s, c, t: num(c.get("lots_in_sale"), 1),
    "comp_vacant": lambda q, s, c, t: float(group(c.get("bldgclass_at_sale")) == "vacant"),
    "same_class": lambda q, s, c, t: float(group(c.get("bldgclass_at_sale")) == s["cls"]),
    "both_open_land": lambda q, s, c, t: float(group(c.get("bldgclass_at_sale")) in OPEN and s["cls"] in OPEN),
    "built_gap": lambda q, s, c, t: abs(num(c.get("built_ratio")) - s["ratio"]),
    "assess_gap": lambda q, s, c, t: _gap(c.get("l_city"), s["city"], 0.7),
    "fundamentals_gap": lambda q, s, c, t: _gap(c.get("l_fund"), s.get("fundamentals"), 0.35),
}
OPEN = ("vacant", "garage")


GAPS = ["dist_km", "years_before", "size_gap", "land_gap", "front_gap", "far_gap", "same_nta", "same_family", "same_zone", "price_level_gap", "subway_gap", "foot_gap", "permit_lag", "lots_in_sale", "comp_vacant", "same_class",
        "both_open_land", "built_gap", "assess_gap", "asis_gap", "profile_gap", "fundamentals_gap"]      # the order of the training code
ALIKE = {"same_nta", "same_family", "same_zone", "same_class", "both_open_land"}     # 1 = alike, so they count the other way round


def _f(v) -> float:
    return NAN if v is None else float(v)


@lru_cache(maxsize=1)
def _needed() -> list[str]:
    """The gaps steps 2 and 4 really use, and the ones the reason next to a sale is written from."""
    m = model()
    return list(dict.fromkeys(["price_level_gap", "size_gap", "far_gap", "assess_gap", "same_family"] + [k for ks in m["topics"].values() for k in ks] + [GAPS[j - 18] for j in m["inputs"]["sale"] if 18 <= j < 45] + ["dist_km", "years_before"]))


def _topics(f: dict, scale: dict) -> list[float]:
    """One number per topic: the average of its gaps, each in units of its usual spread. Distance, date, sizes and the fundamentals gap count on a log scale."""
    m = model()
    unit = {k: (math.log(f[k] + 0.1) if k in m["log"] else -f[k] if k in ALIKE else f[k]) / scale[k] for ks in m["topics"].values() for k in ks}
    return [sum(unit[k] for k in ks) / len(ks) for ks in m["topics"].values()]


def validation_inputs(s: dict, c: dict, t: date, f: dict) -> list[float]:
    """What step 2 looks at: the sale's price against what is known about it, a few gaps to the lot, and the sale's own facts (l_site, stored in the same order). Same order as universe.json."""
    y = math.log(max(num(c.get("price_per_bsf")), 1))
    own = [y - _f(c.get("l_fund")), y - _f(s["levels"].get(c.get("nta_code"))), y - _f(c.get("l_city")), NAN, y - _f(c.get("l_own")), _f(c.get("own_years")), y, num(c.get("lots_in_sale"), 1),
           max((c["first_permit_date"] - c["sale_date"]).days, 0) / 365.25 if c.get("first_permit_date") else 0.0, math.log(max(num(c.get("bsf")), 1)), num(c.get("max_far")), num(c.get("built_ratio")), math.log(max(num(c.get("sale_price")), 1)),
           float(group(c.get("bldgclass_at_sale")) == "vacant"), num(c.get("homes")), (t - c["sale_date"]).days / 365.25, float(c.get("borough_name") == "Manhattan"), float(c.get("borough_name") == "Brooklyn")]
    use = model()["inputs"]["sale"]
    head = [own[j] if j < 18 else (-f[GAPS[j - 18]] if GAPS[j - 18] in ALIKE else f[GAPS[j - 18]]) for j in use if j < 45]
    return head + [_f(v) for v in c.get("l_site") or [None] * (len(use) - len(head))]


def score(subject: dict, s: dict, rows: list[dict], t: date) -> None:
    """Both copies of the model score and adjust every sale, and the two are averaged. Sets on each sale: score (log weight), adjust, evidence, factors, and the two
    copies' own numbers (parts). The validation models only run on sales that could still make the top 8 with a perfect score, which changes nothing."""
    ws, ms = zip(*blend(t))
    most, a = model()["most"], area(subject)
    for c in rows:
        c["parts"], c["todo"], c["evidence"], gaps = [], [], None, []
        for m, fund in zip(ms, s["funds"]):
            q, cc = {**s, "fundamentals": fund}, {**c, "l_fund": c.get(m["fund"])}
            f = {k: GAP[k](subject, q, cc, t) for k in _needed()}
            z = _topics(f, m["scale"])
            h = cc["l_fund"]
            g = fund - float(h) if h is not None and ok(fund) else 0.0                            # above 0: the site is the better one
            lo, hi = m["gap_limits"]
            c["parts"].append([-sum((v - mu) / d * w for v, mu, d, w in zip(z, m["mean"], m["sd"], m["weights"][a])), m["share"][a] * min(max(g, lo), hi)])
            c["todo"].append((q, cc, f))
            gaps.append(abs(g))
            c["factors"] = f
        c["differs"], c["adjust"] = sum(w * g for w, g in zip(ws, gaps)), sum(w * p[1] for w, p in zip(ws, c["parts"]))
        c["copy_weights"] = ws
        c["distance_km"] = round(haversine_m(subject["lat"], subject["lon"], c["lat"], c["lon"]) / 1000, 2)

    def cost(m, q):                                                                               # what a noise level takes off the score
        return (q - m["mean"][-1]) / m["sd"][-1] * m["weights"][a][-1]

    bound = {id(c): sum(w * (p[0] - cost(m, m["noise"][0])) for w, p, m in zip(ws, c["parts"], ms)) for c in rows}
    done: list[float] = []
    for c in sorted(rows, key=lambda c: bound[id(c)], reverse=True):
        todo = c.pop("todo")
        if len(done) >= most and not c.get("added_by_user") and bound[id(c)] < sorted(done, reverse=True)[most - 1]:
            c["score"] = -60.0 + bound[id(c)]                                                     # cannot make it even with a perfect score
            continue
        ev = []
        for p, m, (q, cc, f) in zip(c["parts"], ms, todo):
            n = min(max(m["run_validation"](validation_inputs(q, cc, t, f)), m["noise"][0]), m["noise"][-1])
            ev.append(100 * (1 - bisect.bisect_left(m["noise"], n) / (len(m["noise"]) - 1)))
            p[0] -= cost(m, n)
        c["evidence"], c["score"] = round(sum(w * v for w, v in zip(ws, ev))), sum(w * p[0] for w, p in zip(ws, c["parts"]))
        if not c.get("added_by_user"):
            done.append(c["score"])


def choose(rows: list[dict]) -> list[dict]:
    """The best 4, then up to 8 while a sale still earns at least a tenth of the best sale's weight."""
    m = model()
    best = sorted(rows, key=lambda c: c["score"], reverse=True)[: m["most"]]
    return best[: max(m["least"], sum(math.exp(c["score"] - best[0]["score"]) >= m["worth"] for c in best))] if best else []


def disagreement(chosen: list[dict]) -> float:
    """How far apart (log) the short and the long memory copies value the site on the same chosen comps. Widens the range."""
    if not chosen:
        return 0.0
    ws, v = chosen[0]["copy_weights"], []
    for k in range(len(ws)):
        top = max(c["parts"][k][0] for c in chosen)
        w = [math.exp(c["parts"][k][0] - top) for c in chosen]
        v.append(sum(x * (math.log(max(num(c.get("price_per_bsf")), 1)) + c["parts"][k][1]) for x, c in zip(w, chosen)) / (sum(w) or 1))
    short, long_ = (sum(ws[k] * v[k] for k in range(g, len(ws), 2)) / sum(ws[g::2]) for g in (0, 1))      # copies come in pairs: short memory, long memory
    return abs(short - long_)


def reason(c: dict) -> str:
    f = c.get("factors") or {}
    bits = [f"{f.get('dist_km', 0):.1f} km away"]
    for key, lim, text in (("fundamentals_gap", .2, "similar fundamentals"), ("price_level_gap", .12, "similar land prices nearby"), ("size_gap", .4, "similar buildable size"), ("far_gap", .5, "similar density allowed"), ("assess_gap", .4, "similar city valuation"), ("years_before", 1, "recent sale")):
        if f.get(key, 9) < lim:
            bits.append(text)
    if f.get("same_family"):
        bits.append("same zoning family")
    e = c.get("evidence")
    if e is not None and (e >= 75 or e <= 25):
        bits.append("price well supported by its own facts" if e >= 75 else "price out of line with its own facts, so it counts less")
    if abs(c.get("adjust") or 0) >= 0.02:
        bits.append(f"adjusted {100 * (math.exp(c['adjust']) - 1):+.0f}% for how the site differs")
    return ", ".join(bits)


# ---------------------------------------------------------------- fundamentals
def fundamentals(subject: dict, s: dict, t: date) -> list[float]:
    """log $/BSF the lot's own facts suggest, by each copy of the model. Only ever used as a gap between a site and a comp, to weigh and adjust that comp."""
    f = s["f"]
    v = {"lat": subject["lat"], "lon": subject["lon"], "day": (t - D0).days, "lbsf": s["lbsf"], "lland": s["land"], "lfront": s["front"], "far": s["far"], "far_up": f["far_up"], "ratio": s["ratio"], "asis": s["asis"], "lav": s["city"],
         "lots": f["lots"], "subway": num(subject.get("subway_dist_m")), "lped": s["foot"], "overlay": f["overlay"], "special": f["special"], "units": f["homes"], "built": f["year_built"]}
    x = [float(v[k]) for k in model()["site_inputs"]] + [s["level"], s["last"], s["last_years"], s["trend"]] + [float(s["cls"] == k) for k in SITE_CLASSES] + [float(s["boro"] == b) for b in ("Manhattan", "Brooklyn", "Queens", "Bronx")]
    x += [0.0] * 28                                                                              # the 28 blends of the profile, no longer used: the raw facts took their place
    fam = s["family"]
    x += [0.0, f["assess_land"] / max(f["assess_land"], f["city_value"] * .45, 1) if f["city_value"] > 0 else NAN, 0.0, 0.0, 0.0, float(fam == "Residential"), float(fam == "Commercial"), float(fam == "Manufacturing"), 0.0]
    x += f.get("raw") or [0.0] * model()["raw_facts"]
    x = [float(x[k]) for k in model()["inputs"]["site"]]
    return [sum(run(x) for run in m["run_site"]) / len(m["run_site"]) for _, m in blend(t)]


def half_width(spread: float, unlike: float, disagree: float = 0.0) -> float:
    a, b, c, d = model()["range"]
    return min(max(a + b * spread + c * unlike + d * disagree, 0.15), 0.9)
