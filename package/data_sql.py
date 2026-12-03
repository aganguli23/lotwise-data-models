"""The database reads that feed valuation_rules.value_lot (the same queries go into the app's backend).

Tables (see db/schema.sql): dev_site_sales (one row per sale; a lot's latest row describes the lot), comp_features
(foot traffic), lot_profiles (profile vector for the market segment), structure_comps (real air rights / ground lease
deals). Model-free: these only read data."""
BOROUGHS = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}

# lots the app can value: a development-site sale on record with a location, buildable SF and a stored profile
VALUABLE_LOTS_SQL = """SELECT DISTINCT s.primary_bbl AS bbl FROM dev_site_sales s JOIN lot_profiles p ON p.bbl = s.primary_bbl
                       WHERE s.lat IS NOT NULL AND s.bsf > 0 AND s.nta_code IS NOT NULL"""

LOT_SQL = """SELECT s.primary_bbl AS bbl, s.lat, s.lon, s.bsf, s.max_far, s.lotfront, s.zonedist1, s.nta_code, s.mih,
                    s.subway_dist_m, s.bldgarea, s.borough_name, f.ped_count, p.vec AS profile_vec,
                    s.sale_id, s.sale_date, s.price_per_bsf, s.first_permit_date
             FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id) JOIN lot_profiles p ON p.bbl = s.primary_bbl
             WHERE s.primary_bbl = %s AND s.lat IS NOT NULL AND s.bsf > 0 AND s.nta_code IS NOT NULL
             ORDER BY s.sale_date DESC LIMIT 1"""

SALES_SQL = """SELECT s.sale_id, s.sale_date, s.primary_bbl, s.lat, s.lon, s.price_per_bsf, s.bsf, s.max_far, s.lotfront,
                      s.nta_code, s.zoning_family, s.zonedist1, s.subway_dist_m, s.lots_in_sale, s.first_permit_date,
                      s.bldgclass_at_sale, s.cluster AS segment, f.ped_count
               FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
               WHERE s.usable_for_model AND NOT s.ppbsf_outlier AND s.lat IS NOT NULL AND s.borough_name = %s AND s.sale_date < %s"""

NTA_LEVELS_SQL = """SELECT nta_code, percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_bsf) AS med, count(*) AS n
                    FROM dev_site_sales WHERE usable_for_model AND NOT ppbsf_outlier AND sale_date < %s::date
                      AND sale_date >= %s::date - make_interval(months => 24) AND nta_code IS NOT NULL GROUP BY nta_code"""

STRUCTURE_DEALS_SQL = """SELECT structure, deal_date, bbl, lat, lon, lot_bsf, max_far, nta_code, zonedist1, subway_dist_m,
                                fit_weight, comp_metric_value, comp_metric_sf
                         FROM structure_comps WHERE lat IS NOT NULL AND implied_multiple IS NOT NULL AND fit_weight > 0
                           AND NOT is_synthetic AND verified"""


def load(cx, bbl, as_of):
    """Everything value_lot needs for one lot (cx: a psycopg connection with dict rows). None if the lot is not covered."""
    lot = cx.execute(LOT_SQL, (bbl,)).fetchone()
    if not lot:
        return None
    lot = dict(lot)
    lot["profile_vec"] = list(lot["profile_vec"]) if lot.get("profile_vec") is not None else None
    sales = [dict(r) for r in cx.execute(SALES_SQL, (lot["borough_name"], as_of)).fetchall()]
    levels = {r["nta_code"]: float(r["med"]) for r in cx.execute(NTA_LEVELS_SQL, (as_of, as_of)).fetchall() if r["n"] >= 3}
    deals = [dict(r) for r in cx.execute(STRUCTURE_DEALS_SQL).fetchall()]
    return {"lot": lot, "sales": sales, "nta_levels": levels, "structure_deals": deals}
