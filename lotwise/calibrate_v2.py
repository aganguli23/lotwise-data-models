"""MVP v1 calibration (run from the Mac or Admin > Calibration).

1. fee_nta        Reverse-value every model-usable development-site sale from 2018 on, as of its own sale date, with the
                  live engine (5 comps, 2 years, own lot excluded). implied = actual $/BSF / comps base. Aggregate log
                  multiples by NTA and shrink toward 1.0 (3 pseudo-sales) and toward adjacent NTAs. Iterated, because the
                  comps base itself is normalized by the multiples.
2. backfill       For every structure comp (real and synthetic): the engine's fee $/BSF at its lot as of deal_date
                  -> engine_base_ppbsf, implied_multiple = comp_metric_per_bsf / engine_base_ppbsf.
3. structure_nta  Real comps only (synthetic are for training and tests). Per Manhattan and Brooklyn NTA and structure: fit-weighted
                  log-mean of implied multiples, a pull from adjacent NTAs (half weight) and the broker prior counted as
                  prior_n comps (settings.structure_rules: air rights 3 around 0.50, ground lease 12 around 0.04, tuned by
                  backtest). The Manhattan + Brooklyn level goes to structure_factors.
4. backtest       Leave-one-out on real comps with the live comp-anchored rule (engines.devsite.structure_per_unit).
Every run writes a calibration_batches row with before/after so it can be reviewed and rolled back."""
import math
import statistics
from collections import defaultdict
from datetime import date

from . import db
from .calibration import subject_from_sale
from .engines import devsite, lotmult, params
import numpy as np

WINSOR = 1.0            # clip |log implied| at this before averaging (one bad deal cannot swing an NTA)
PRIOR_N = 3.0
NEIGHBOR_W = 0.5


def _adjacency() -> dict[str, list[str]]:
    adj = defaultdict(list)
    for r in db.all("SELECT nta_code, neighbor FROM nta_adjacency"):
        adj[r["nta_code"]].append(r["neighbor"])
    return adj


def _clip(x: float) -> float:
    return max(-WINSOR, min(WINSOR, x))


def _shrink(own: list[tuple[float, float]], nb: list[tuple[float, float]], prior_log: float,
            prior_n: float | None = None, neighbor_w: float | None = None) -> tuple[float, float, float]:
    """own / nb: [(log value, weight)]. Returns (log multiple, effective weight, weighted sd of own+nb)."""
    pn = PRIOR_N if prior_n is None else prior_n
    nw = NEIGHBOR_W if neighbor_w is None else neighbor_w
    w_own = sum(w for _, w in own)
    w_nb = sum(w for _, w in nb) * nw
    num = sum(l * w for l, w in own) + sum(l * w * nw for l, w in nb) + prior_log * pn
    den = w_own + w_nb + pn
    mu = num / den
    pts = own + [(l, w * nw) for l, w in nb]
    tw = sum(w for _, w in pts)
    sd = math.sqrt(sum(w * (l - mu) ** 2 for l, w in pts) / tw) if tw > 0 else None
    return mu, w_own + w_nb, sd


# ---------------------------------------------------------------- 1. fee NTA multiples
def fee_implied(year_from: int = 2018, before: str | None = None) -> list[dict]:
    rows = db.all("""SELECT s.*, f.ped_count FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
                     WHERE s.usable_for_model AND NOT s.ppbsf_outlier AND s.lat IS NOT NULL AND s.nta_code IS NOT NULL
                       AND s.first_permit_date IS NOT NULL
                       AND s.sale_year >= %s AND (%s::date IS NULL OR s.sale_date < %s::date)""", (year_from, before, before))
    out = []
    for r in rows:
        subj = subject_from_sale(r)
        f = devsite.fee_ppbsf(subj, str(r["sale_date"]), exclude_bbl=subj["bbl"])
        if len(f["chosen"]) < 5 or f["meta"]["window_widened"] or not f["base"]:
            continue
        out.append({"sale_id": r["sale_id"], "nta_code": r["nta_code"], "sale_date": r["sale_date"],
                    "actual": float(r["price_per_bsf"]), "base": f["base"], "x": lotmult.raw_x(r),
                    "log_implied": math.log(float(r["price_per_bsf"]) / f["base"])})
    return out


def fee_multiples_from(implied: list[dict]) -> dict[str, dict]:
    """BYM2 fit (lotwise.bym2) of each sale's log(actual / comps base) on its standardized lot features plus a spatial NTA
    effect over every NTA in the city (neighbors = shared boundary). Returns {nta: {multiple, n, eff_weight, spread, se}}
    with the area part exp(b0 + u_nta), plus '_lot_model' (feature means, sds, beta and the fitted hyperparameters) for
    the lot part. Log ratios are clipped at +-WINSOR first, as before, so one odd sale cannot swing an area."""
    from . import bym2
    codes = sorted({r["nta_code"] for r in db.all("SELECT nta_code FROM nta_2020")} | {x["nta_code"] for x in implied})
    ix = {c: i for i, c in enumerate(codes)}
    edges = [(ix[r["nta_code"]], ix[r["neighbor"]]) for r in db.all("SELECT nta_code, neighbor FROM nta_adjacency")
             if r["nta_code"] in ix and r["neighbor"] in ix]
    Xr = np.array([[np.nan if v is None else float(v) for v in x["x"]] for x in implied], dtype=float)
    mean = np.nanmean(Xr, 0)
    sd = np.nanstd(Xr, 0)
    sd[~(sd > 0)] = 1.0
    mean = np.nan_to_num(mean)
    Z = np.where(np.isnan(Xr), 0.0, (Xr - mean) / sd)
    y = np.array([_clip(x["log_implied"]) for x in implied])
    f = bym2.fit(y, Z, np.array([ix[x["nta_code"]] for x in implied]), len(codes), edges)
    n_by = defaultdict(int)
    for x in implied:
        n_by[x["nta_code"]] += 1
    res = {c: {"multiple": round(math.exp(f["area_log"][i]), 4), "n": n_by[c], "eff_weight": float(n_by[c]),
               "spread": round(f["sigma_e"], 3), "se": round(f["area_se"][i], 4)} for c, i in ix.items()}
    res["_lot_model"] = {"features": lotmult.FEATURES, "mean": mean.tolist(), "sd": sd.tolist(), "beta": f["beta"],
                         "beta_sd": f["beta_sd"], "b0": f["b0"], "sigma_e": f["sigma_e"], "sigma_u": f["sigma_u"],
                         "rho": f["rho"], "sales": f["n"], "areas": len(codes), "model": "BYM2 + lot features"}
    return res


def write_fee_multiples(res: dict[str, dict], who: str, notes: str):
    lm = res.get("_lot_model")
    if lm is not None:
        db.run("DELETE FROM model_registry WHERE name = 'fee_lot_multiple' RETURNING name")
        db.run("""INSERT INTO model_registry (name, version, kind, metrics, active, notes) VALUES
                  ('fee_lot_multiple', %s, 'bym2', %s, true, %s) RETURNING name""",
               (f"bym2-{date.today().isoformat()}", db.J(lm), notes))
        lotmult.reset()
    for c, m in res.items():
        if c.startswith("_"):
            continue
        db.run("""INSERT INTO nta_multiples (nta_code, multiple, comp_count, spread, approved_by, notes, is_placeholder, se, updated_at)
                  VALUES (%s,%s,%s,%s,%s,%s,%s,%s,now())
                  ON CONFLICT (nta_code) DO UPDATE SET multiple = EXCLUDED.multiple, comp_count = EXCLUDED.comp_count,
                    spread = EXCLUDED.spread, approved_by = EXCLUDED.approved_by, notes = EXCLUDED.notes,
                    is_placeholder = EXCLUDED.is_placeholder, se = EXCLUDED.se, updated_at = now() RETURNING nta_code""",
               (c, m["multiple"], m["n"], m["spread"], who, notes, False, m.get("se")))
        db.run("INSERT INTO nta_multiple_history (nta_code, multiple, changed_by, notes) VALUES (%s,%s,%s,%s) RETURNING id",
               (c, m["multiple"], who, notes))


def fee_error(implied_eval: list[dict], res: dict) -> float:
    """Median |log(predicted / actual)| where predicted = base x the subject's fee multiple (area x lot part).
    res = fee_multiples_from output ({} = no multiple)."""
    lm = res.get("_lot_model")
    errs = []
    for x in implied_eval:
        m = res.get(x["nta_code"], {}).get("multiple", 1.0) if res else 1.0
        lot = sum(b * v for b, v in zip(lm["beta"], lotmult.standardize(x["x"], lm))) if lm else 0.0
        errs.append(abs(x["log_implied"] - math.log(m) - lot))
    return round(statistics.median(errs), 4) if errs else None


def calibrate_fee(who: str = "calibrate_v2", iterations: int = 3, log=print) -> dict:
    """No multiple is applied to land $/BSF any more (2026-12-03, user rule): land $/BSF is the comps' weighted average.
    This step only retires the old fee multiples (all NTAs back to 1.0, the BYM2 lot model off)."""
    return retire_fee_multiples(who, log=log)


def retire_fee_multiples(who: str = "calibrate_v2", log=print) -> dict:
    before = {r["nta_code"]: float(r["multiple"]) for r in db.all("SELECT nta_code, multiple FROM nta_multiples")}
    note = "retired 2026-12-03: no multiple on land $/BSF (the comps' weighted average is the land value)"
    db.run("""UPDATE nta_multiples SET multiple = 1.0, se = NULL, spread = NULL, comp_count = 0, approved_by = %s, notes = %s,
              is_placeholder = false, updated_at = now() RETURNING nta_code""", (who, note))
    db.run("UPDATE model_registry SET active = false, notes = %s WHERE name = 'fee_lot_multiple' RETURNING name", (note,))
    lotmult.reset()
    b = db.run("INSERT INTO calibration_batches (created_by, kind, summary, before, after) VALUES (%s,'fee_nta',%s,%s,%s) RETURNING id",
               (who, db.J({"retired": True, "note": note}), db.J(before), db.J({k: 1.0 for k in before})))
    log(f"  fee multiples retired: {len(before)} NTAs set to 1.0")
    return {"batch_id": b["id"], "retired": len(before)}


# ---------------------------------------------------------------- 2. structure comps backfill
def subject_from_comp(r: dict) -> dict:
    from .lot_profile import stored_factor
    return {"ok": True, "bbl": r["bbl"], "lat": r["lat"], "lon": r["lon"], "nta_code": r["nta_code"], "zonedist1": r.get("zonedist1"),
            "max_far": float(r.get("max_far") or 0), "bsf": float(r.get("lot_bsf") or 0), "mih": r.get("mih"),
            "subway_dist_m": r.get("subway_dist_m"), "ped": None, "far_resolved": True,
            "lotfront": stored_factor(r["bbl"], "lot_front") if r.get("bbl") else None}


BOROUGH = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
JUNK_CLASS = r"^(R[0-9A-Z]|C6|C8|D0|D4|A8)"   # condo units, co-op shares and shared-lot bungalows: unit resales, not site sales
OUTLIER_Z = 3.0                                # robust z (log scale, MAD) past which a comp is excluded


def clean_land_ppbsf(r: dict, km: float = 1.5, n_min: int = 5) -> dict | None:
    """Land value check for a structure comp whose ratio to the engine's land value is an outlier: the median $/BSF of
    real development-site sales of nearby land in the same borough, around the deal date. Unit and co-op resales,
    condo lots and sales under 10% of the borough median are left out, and each lot counts once (its median sale), so one
    lot sold piecemeal cannot fill the sample. Looks back 2 years; if that has under n_min lots (the 2016 start of the
    sales data), the window also takes the year after the deal."""
    boro = BOROUGH.get(str(r["bbl"])[:1])
    d = r["deal_date"] if isinstance(r["deal_date"], date) else date.fromisoformat(str(r["deal_date"]))
    for radius in (km, km * 2):
        for after_months in (0, 12):
            rows = db.all("""WITH s AS (
                    SELECT primary_bbl, price_per_bsf, lat, lon FROM dev_site_sales
                    WHERE usable_for_model AND NOT ppbsf_outlier AND lat IS NOT NULL AND borough_name = %(b)s
                      AND sale_date >= %(d)s::date - interval '2 years' AND sale_date < %(d)s::date + make_interval(months => %(a)s)
                      AND coalesce(bldgclass_at_sale, '') !~ %(junk)s
                      AND NOT (right(primary_bbl, 4)::int BETWEEN 1001 AND 7599)
                      AND coalesce(primary_bbl, '') <> coalesce(%(own)s, '')
                      AND price_per_bsf >= 0.1 * (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_bsf) FROM dev_site_sales
                                                  WHERE usable_for_model AND borough_name = %(b)s
                                                    AND sale_date >= %(d)s::date - interval '2 years' AND sale_date < %(d)s::date + make_interval(months => %(a)s)))
                SELECT primary_bbl, percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_bsf) ppbsf,
                       avg(lat) lat, avg(lon) lon FROM s GROUP BY primary_bbl""",
                          {"b": boro, "d": d, "a": after_months, "junk": JUNK_CLASS, "own": r["bbl"]})
            near = [x for x in rows if devsite.haversine_m(float(r["lat"]), float(r["lon"]), float(x["lat"]), float(x["lon"])) <= radius * 1000]
            if len(near) >= n_min:
                base = statistics.median(float(x["ppbsf"]) for x in near)
                return {"land_ppbsf": round(base, 2), "lots": len(near), "km": radius, "months_after": after_months}
    return None


def _robust_z(xs: list[float]) -> list[float]:
    m = statistics.median(xs)
    mad = 1.4826 * statistics.median(abs(x - m) for x in xs) or 1e-9
    return [(x - m) / mad for x in xs]


def backfill_structure(who: str = "calibrate_v2", log=print) -> dict:
    """Engine land value at each structure comp's lot on its deal date -> implied multiple. When that ratio is an outlier
    (past the averaging clip around the broker prior), the land value is rechecked from clean nearby land sales around
    the deal date (clean_land_ppbsf) and used instead if it differs from the engine's by more than 2x: the engine's 5 comps
    there were unit resales or came from another borough. Then comps whose price per SF is still a major outlier
    (robust z over 3 on the ratio to land, or on the raw price per SF within structure and borough) are excluded: their
    implied multiple is cleared, so neither calibration nor live valuations use them."""
    rows = db.all("SELECT * FROM structure_comps WHERE lat IS NOT NULL AND comp_metric_value > 0 AND comp_metric_sf > 0")
    done, weak, fixed = 0, 0, 0
    out = []
    for r in rows:
        f = devsite.fee_ppbsf(subject_from_comp(r), str(r["deal_date"]), exclude_bbl=r["bbl"])
        if not f["fee_ppbsf"]:
            continue
        metric = float(r["comp_metric_value"]) / float(r["comp_metric_sf"])
        land, implied = f["fee_ppbsf"], metric / f["fee_ppbsf"]
        quality = "ok" if len(f["chosen"]) >= 5 and not f["meta"]["window_widened"] else "widened_window"
        det = {"base_quality": quality, "base_window_years": f["meta"]["window_years"], "base_comps": len(f["chosen"]),
               "base_source": "engine", "engine_fee_ppbsf": round(f["fee_ppbsf"], 2), "excluded": None}
        prior = params.PRIORS[r["structure"]]
        if abs(math.log(implied / prior)) > WINSOR:
            c = clean_land_ppbsf(r)
            if c:
                det["clean_land"] = c
                if abs(math.log(c["land_ppbsf"] / land)) > math.log(2):
                    land, implied = c["land_ppbsf"], metric / c["land_ppbsf"]
                    det.update({"base_source": "clean_local_land", "base_quality": "ok"})
                    fixed += 1
        weak += det["base_quality"] != "ok"
        out.append((r, metric, land, implied, det))
    # major price per SF outliers: on the ratio to land, and on the raw price per SF (structure x borough)
    for s in ("air_rights", "ground_lease"):
        grp = [o for o in out if o[0]["structure"] == s and not o[0]["is_synthetic"]]
        for o, z in zip(grp, _robust_z([math.log(o[3]) for o in grp])):
            o[4]["ratio_z"] = round(z, 2)
            if abs(z) > OUTLIER_Z:
                o[4]["excluded"] = f"price per SF {'high' if z > 0 else 'low'} against the lot's land value (robust z {z:+.1f})"
        for b in ("1", "3"):
            sub = [o for o in grp if str(o[0]["bbl"])[:1] == b]
            if len(sub) < 10:
                continue
            for o, z in zip(sub, _robust_z([math.log(o[1]) for o in sub])):
                o[4]["raw_z"] = round(z, 2)
                if abs(z) > OUTLIER_Z and not o[4]["excluded"]:
                    o[4]["excluded"] = f"raw price per SF {'high' if z > 0 else 'low'} for {BOROUGH[b]} (robust z {z:+.1f})"
    excluded = 0
    for r, metric, land, implied, det in out:
        excluded += bool(det["excluded"])
        db.run("""UPDATE structure_comps SET engine_base_ppbsf = %s, implied_multiple = %s,
                  detail = detail || %s WHERE id = %s RETURNING id""",
               (round(land, 2), None if det["excluded"] else round(implied, 5), db.J(det), r["id"]))
        done += 1
    log(f"  backfilled {done} structure comps ({weak} on a widened fee window, {fixed} on clean local land value, "
        f"{excluded} excluded as price per SF outliers)")
    return {"backfilled": done, "widened_window": weak, "clean_land": fixed, "excluded": excluded}


# ---------------------------------------------------------------- 3. structure multiples by NTA
def structure_lot_x(r: dict) -> list:
    return lotmult.raw_x({"bsf": r.get("lot_bsf"), "max_far": r.get("max_far"), "subway_dist_m": r.get("subway_dist_m"),
                          "zonedist1": r.get("zonedist1"), "mih": r.get("mih")})


def structure_multiples_from(rows: list[dict], structure: str, prior_n: float | None = None,
                             neighbor_w: float | None = None) -> tuple[dict, float]:
    """Air rights / ground lease multiples, plain linear regression (final_simple): the broker default (air rights 50% of
    land $/BSF, ground lease year-1 rent 4% of land value) shifted by the real deals.

        log(implied / default) = g + x . beta + d_nta + e,     weighted least squares with each deal's fit_weight

    Ridge penalties pull every shift toward the default: g and each d_nta by prior_n pseudo-deals (structure_rules.prior_n:
    air rights 3, ground lease 12), beta by 10 (standardized lot features). An NTA with no deal of its own takes the
    deal-weighted average d of its adjacent NTAs (spreading to neighbors), else 0. Every multiple is then clipped to the
    hard caps params.STRUCTURE_CAPS (air rights 20-75%, ground lease 2-10%) when it is used."""
    cfg = params.setting("structure_rules")
    prior_n = float(cfg["prior_n"][structure]) if prior_n is None else prior_n
    prior = params.PRIORS[structure]
    lo, hi = params.STRUCTURE_CAPS[structure]
    codes = sorted(r["nta_code"] for r in db.all("SELECT nta_code FROM nta_2020 WHERE nta_code LIKE 'MN%%' OR nta_code LIKE 'BK%%'"))
    rows = [r for r in rows if r.get("nta_code") in set(codes)]
    if not rows:
        return {c: {"multiple": prior, "n": 0, "eff_weight": 0.0, "spread": None, "prior": prior} for c in codes}, prior
    Xr = np.array([[np.nan if v is None else float(v) for v in structure_lot_x(r)] for r in rows], dtype=float)
    mean = np.nan_to_num(np.nanmean(Xr, 0))
    sd = np.nanstd(Xr, 0)
    sd[~(sd > 0)] = 1.0
    Z = np.where(np.isnan(Xr), 0.0, (Xr - mean) / sd)
    y = np.array([_clip(math.log(float(r["implied_multiple"]) / prior)) for r in rows])
    w = np.array([float(r["fit_weight"]) for r in rows])
    own = sorted({r["nta_code"] for r in rows})
    ia = {c: k for k, c in enumerate(own)}
    n, p = Z.shape
    D = np.zeros((n, len(own)))
    D[np.arange(n), [ia[r["nta_code"]] for r in rows]] = 1.0
    H = np.hstack([np.ones((n, 1)), Z, D])
    pen = np.array([prior_n] + [10.0] * p + [prior_n] * len(own))
    theta = np.linalg.solve(H.T @ (w[:, None] * H) + np.diag(pen), H.T @ (w * y))
    g, beta, d = float(theta[0]), theta[1:1 + p], theta[1 + p:]
    resid = y - H @ theta
    se = math.sqrt(float(np.sum(w * resid ** 2) / max(1.0, np.sum(w))))
    adj = _adjacency()
    w_by, n_by = defaultdict(float), defaultdict(int)
    for r in rows:
        w_by[r["nta_code"]] += float(r["fit_weight"])
        n_by[r["nta_code"]] += 1
    res = {}
    for c in codes:
        if c in ia:
            dc = float(d[ia[c]])
        else:
            nb = [(float(d[ia[x]]), w_by[x]) for x in adj.get(c, []) if x in ia]
            dc = sum(v * wt for v, wt in nb) / sum(wt for _, wt in nb) if nb else 0.0
        res[c] = {"multiple": round(min(hi, max(lo, prior * math.exp(g + dc))), 5), "n": n_by[c], "eff_weight": round(w_by[c], 2),
                  "spread": round(se, 3), "prior": prior}
    res["_lot_model"] = {"features": lotmult.FEATURES, "mean": mean.tolist(), "sd": sd.tolist(), "beta": beta.tolist(),
                         "b0": g, "sigma_e": se, "deals": n, "prior": prior, "caps": [lo, hi],
                         "model": "ridge linear regression + lot features (capped)"}
    return res, min(hi, max(lo, prior * math.exp(g)))


RANGE_REF = {"air_rights": (0.20, 0.75), "ground_lease": (0.02, 0.10)}   # the user's expected ranges for the multiples


def multiple_ranges(res: dict, rows: list[dict], lm: dict | None, structure: str) -> dict:
    """Spread of the fitted multiples: the NTA (area) multiples, and the full multiples (area x lot part) on the deal lots,
    with the share inside RANGE_REF (AR 20-75%, GL 2-10%)."""
    lo, hi = RANGE_REF[structure]

    def stats_(v):
        v = sorted(v)
        q = lambda p: round(v[min(len(v) - 1, int(p * (len(v) - 1)))], 4)  # noqa: E731
        return {"n": len(v), "min": q(0), "p5": q(0.05), "median": q(0.5), "p95": q(0.95), "max": q(1),
                "in_range_pct": round(100 * sum(lo <= x <= hi for x in v) / len(v), 1)}
    nta = [v["multiple"] for k, v in res.items() if not k.startswith("_")]
    lots = [params.apply_structure_lot(res.get(r["nta_code"], {}).get("multiple", params.PRIORS[structure]), structure_lot_x(r), lm, structure)
            for r in rows]
    return {"nta": stats_(nta), "deal_lots": stats_(lots) if lots else None}


def calibrate_structures(who: str = "calibrate_v2", log=print, exclude_ids=()) -> dict:
    summary = {}
    before = {f"{r['nta_code']}|{r['structure']}": float(r["multiple"]) for r in db.all("SELECT * FROM nta_structure_multiples")}
    after = {}
    for s in ("air_rights", "ground_lease"):
        rows = db.all("""SELECT * FROM structure_comps WHERE structure = %s AND NOT is_synthetic AND verified AND fit_weight > 0
                           AND implied_multiple > 0 AND coalesce(detail->>'base_quality', 'ok') = 'ok' AND NOT (id = ANY(%s))""",
                      (s, list(exclude_ids) or [0]))
        res, level = structure_multiples_from(rows, s)
        lm = res.pop("_lot_model", None)
        db.run("DELETE FROM model_registry WHERE name = %s RETURNING name", (f"structure_lot_{s}",))
        if lm:
            db.run("""INSERT INTO model_registry (name, version, kind, metrics, active, notes) VALUES (%s, %s, 'linreg', %s, true, %s)
                      RETURNING name""", (f"structure_lot_{s}", f"linreg-{date.today().isoformat()}", db.J(lm),
                                          f"{s} multiple: lot part (ridge linear regression, capped), {len(rows)} real deals"))
            params.reset_structure_cache()
        db.run("DELETE FROM nta_structure_multiples WHERE structure = %s RETURNING nta_code", (s,))
        for c, m in res.items():
            db.run("""INSERT INTO nta_structure_multiples (nta_code, structure, multiple, prior, n_comps, eff_weight, spread)
                      VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING nta_code""", (c, s, m["multiple"], m["prior"], m["n"], m["eff_weight"], m["spread"]))
            after[f"{c}|{s}"] = m["multiple"]
        db.run("""INSERT INTO structure_factors (structure, factor, updated_by, notes, is_placeholder, updated_at)
                  VALUES (%s,%s,%s,%s,false,now()) ON CONFLICT (structure) DO UPDATE SET factor = EXCLUDED.factor,
                  updated_by = EXCLUDED.updated_by, notes = EXCLUDED.notes, is_placeholder = false, updated_at = now() RETURNING structure""",
               (s, round(level, 5), who, f"default {params.PRIORS[s]} shifted by {len(rows)} real deals (ridge linear regression, capped)"))
        ws = sorted(float(r["implied_multiple"]) for r in rows)
        summary[s] = {"real_comps": len(rows), "level": round(level, 4), "by_borough": {b: sum(1 for r in rows if str(r["bbl"])[:1] == k) for k, b in (("1", "Manhattan"), ("3", "Brooklyn"))},
                      "median_implied": round(statistics.median(ws), 4) if ws else None,
                      "ntas_with_own_comps": sum(1 for v in res.values() if v["n"]),
                      "ranges": multiple_ranges(res, rows, lm, s),
                      "lot_model": {k: lm[k] for k in ("b0", "sigma_u", "rho", "beta") if k in lm} if lm else None}
        rg = summary[s]["ranges"]
        log(f"  {s}: {len(rows)} real comps, level {level:.4f} (default {params.PRIORS[s]}); NTA multiples {rg['nta']}; "
            f"deal lots {rg['deal_lots']}")
    b = db.run("INSERT INTO calibration_batches (created_by, kind, summary, before, after) VALUES (%s,'structure_nta',%s,%s,%s) RETURNING id",
               (who, db.J(summary), db.J(before), db.J(after)))
    db.run("UPDATE nta_structure_multiples SET run_id = %s RETURNING nta_code", (b["id"],))
    return {"batch_id": b["id"], **summary}


# ---------------------------------------------------------------- backtest (leave one out, real comps)
def backtest_structures(log=print) -> dict:
    """Value each real comp as of its deal date without itself: multiple from the other comps + sway from the others
    nearby. Compare predicted metric ($/rights SF or rent/BSF) with actual. Baselines: prior only, MN+BK level only."""
    out = {}
    for s in ("air_rights", "ground_lease"):
        rows = db.all("""SELECT * FROM structure_comps WHERE structure = %s AND NOT is_synthetic AND verified AND fit_weight > 0
                           AND implied_multiple > 0 AND coalesce(detail->>'base_quality', 'ok') = 'ok'""", (s,))
        errs, e_prior, e_level, per = [], [], [], []
        for r in rows:
            others = [x for x in rows if x["id"] != r["id"]]
            res, level = structure_multiples_from(others, s)
            m = params.apply_structure_lot(res.get(r["nta_code"], {}).get("multiple", level), structure_lot_x(r), res.get("_lot_model"), s)
            subj = subject_from_comp(r)
            near = devsite.structure_comps_near(subj, s, str(r["deal_date"]), exclude_ids=[r["id"]], exclude_bbls=[r["bbl"]])
            pred = devsite.structure_per_unit(s, float(r["engine_base_ppbsf"]), m, near)["per_unit"]
            actual = float(r["comp_metric_value"]) / float(r["comp_metric_sf"])
            err = math.log(pred / actual)
            errs.append(abs(err))
            e_prior.append(abs(math.log(float(r["engine_base_ppbsf"]) * params.PRIORS[s] / actual)))
            e_level.append(abs(math.log(float(r["engine_base_ppbsf"]) * level / actual)))
            per.append({"id": r["id"], "address": r["address"], "nta_code": r["nta_code"], "deal_date": str(r["deal_date"]),
                        "actual": round(actual, 2), "predicted": round(pred, 2), "log_error": round(err, 3), "fit_weight": float(r["fit_weight"])})
        med = lambda xs: round(statistics.median(xs), 3) if xs else None  # noqa: E731
        out[s] = {"n": len(rows), "median_abs_log_error": med(errs), "suggested_band_log": round(1.4826 * statistics.median(errs), 3) if errs else None, "prior_only": med(e_prior), "level_only": med(e_level),
                  "by_borough": {b: {"n": len(v), "median_abs_log_error": med(v)} for b, v in (("Manhattan", [e for e, x in zip(errs, rows) if str(x["bbl"])[:1] == "1"]), ("Brooklyn", [e for e, x in zip(errs, rows) if str(x["bbl"])[:1] == "3"]))},
                  "within_25pct": round(sum(1 for e in errs if e < math.log(1.25)) / len(errs), 2) if errs else None, "rows": per}
        log(f"  backtest {s}: n={len(rows)} median |log err| model {out[s]['median_abs_log_error']} vs prior {out[s]['prior_only']}"
            f" vs MN+BK level {out[s]['level_only']}, within 25%: {out[s]['within_25pct']}")
    db.run("INSERT INTO calibration_batches (created_by, kind, summary) VALUES ('calibrate_v2','backtest',%s) RETURNING id",
           (db.J({k: {kk: vv for kk, vv in v.items()} for k, v in out.items()}),))
    return out


def run_all(who: str = "calibrate_v2", log=print) -> dict:
    log("1/4 fee multiples (retired: none on land $/BSF) ...")
    fee = calibrate_fee(who, log=log)
    log("2/4 structure comps backfill ...")
    bf = backfill_structure(who, log=log)
    log("3/4 structure multiples ...")
    st = calibrate_structures(who, log=log)
    log("4/4 backtest ...")
    bt = backtest_structures(log=log)
    return {"fee": fee, "backfill": bf, "structures": st, "backtest": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in bt.items()}}


if __name__ == "__main__":
    import json
    db.pool.open()
    print(json.dumps(run_all(), indent=1, default=str))
