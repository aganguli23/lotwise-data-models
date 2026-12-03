# Integrating the final_simple model into the Lotwise app

For an agent working inside the app repo ([aganguli23/PiPAIFall2026-002-5](https://github.com/aganguli23/PiPAIFall2026-002-5))
that has not seen this model repo.

## 1. What these two files do

`lotwise_model.py` is the fitted model as plain numbers: 16 k-means market-segment centroids, the linear regression that
weights comparable sales, and the air rights and ground lease multiples. `valuation_rules.py` applies it to one lot:
it picks the 5 comps, takes their weighted average $/BSF as the land value, converts land value to a ground lease
rent and an air rights price, and makes the decision (asking price above, below or in line with market, ±15%).
Neither file fits anything or reads a database; the app passes them rows it has read.

## 2. Files to copy

| From this repo | To the app |
|---|---|
| `package/lotwise_model.py` | `model/lotwise_model.py` |
| `package/valuation_rules.py` | `model/valuation_rules.py` |
| `package/INTEGRATION.md` | `model/INTEGRATION.md` |

`valuation_rules.py` does `import lotwise_model as M`, so put `model/` on the import path
(`sys.path.insert(0, "model")` in `app.py`, before importing it). Do not edit either file: the app adapts to them.
They use only the Python standard library.

## 3. The functions

**`lotwise_model.segment(profile_vec) -> int`**: the lot's market segment from its stored profile vector.
`segment(row["vec"])` for 333 Bedford Avenue's `lot_profiles` row returns `11`.

**`valuation_rules.value_lot(lot, sales, nta_levels, structure_deals, as_of, asking=None, air_rights_sf=None) -> dict`**

- `lot`: one dict with `bbl, lat, lon, bsf, max_far, lotfront, zonedist1, nta_code, mih, subway_dist_m, bldgarea,
  ped_count, profile_vec`.
- `sales`: list of dicts, the borough's comp candidates (columns below), `sale_date` and `first_permit_date` as `date`.
- `nta_levels`: `{nta_code: median $/BSF}`.
- `structure_deals`: list of dicts from `structure_comps`.
- `as_of`: a `date` (today).
- `asking`: `{"fee": 3240000, "ground_lease": 70100, "air_rights": 553000}`, any may be missing.

Example (333 Bedford Avenue, Brooklyn, BBL 3024180001, as of 2026-12-03):

```python
out = value_lot(lot, sales, levels, deals, date(2026, 12, 3), asking={"fee": 3240000})
out["fee"]["land_ppbsf"]     # 455.92  ($/BSF from 5 comps)
out["fee"]["value"]          # 2491626
out["fee"]["verdict"]        # {"label": "Above market", "asking": 3240000, "gap_pct": 30.0, "band_pct": 15}
out["ground_lease"]["value"] # 66722  (year-1 rent, $/yr)
out["air_rights"]["value"]   # 737658 (5,465 unused buildable SF)
```

Each of `fee`, `ground_lease`, `air_rights` has `ok`, `value`, `low`, `high`, `verdict` (or `None` with no asking
price); `fee` also has `land_ppbsf`, `bsf`, `comps` (5 rows with `price_per_bsf` and `weight`); the other two have
`multiple`, `per_unit`, `quantity_sf`, `nearby_deals`. Lots outside Manhattan and Brooklyn get `ok: false` and a
`message` for ground lease and air rights.

## 4. Where the data comes from

The model was fitted on the same Postgres database the app reads (Railway, `LOTWISE_DATABASE_URL`), so the tables and
columns already match. Use these queries (`%s` placeholders, psycopg):

```sql
-- the lot: its latest development-site sale row describes it; it must have a stored profile
SELECT s.primary_bbl AS bbl, s.lat, s.lon, s.bsf, s.max_far, s.lotfront, s.zonedist1, s.nta_code, s.mih,
       s.subway_dist_m, s.bldgarea, s.borough_name, f.ped_count, p.vec AS profile_vec
FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id) JOIN lot_profiles p ON p.bbl = s.primary_bbl
WHERE s.primary_bbl = %s AND s.lat IS NOT NULL AND s.bsf > 0 AND s.nta_code IS NOT NULL
ORDER BY s.sale_date DESC LIMIT 1;

-- comp candidates: the lot's borough, before today
SELECT s.sale_id, s.sale_date, s.primary_bbl, s.lat, s.lon, s.price_per_bsf, s.bsf, s.max_far, s.lotfront,
       s.nta_code, s.zoning_family, s.zonedist1, s.subway_dist_m, s.lots_in_sale, s.first_permit_date,
       s.bldgclass_at_sale, s.cluster AS segment, f.ped_count
FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
WHERE s.usable_for_model AND NOT s.ppbsf_outlier AND s.lat IS NOT NULL AND s.borough_name = %s AND s.sale_date < %s;

-- neighborhood price levels (median $/BSF over the last 24 months, NTAs with 3+ sales)
SELECT nta_code, percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_bsf) AS med, count(*) AS n
FROM dev_site_sales WHERE usable_for_model AND NOT ppbsf_outlier AND sale_date < %s::date
  AND sale_date >= %s::date - make_interval(months => 24) AND nta_code IS NOT NULL GROUP BY nta_code;   -- keep n >= 3

-- real air rights / ground lease deals
SELECT structure, deal_date, bbl, lat, lon, lot_bsf, max_far, nta_code, zonedist1, subway_dist_m,
       fit_weight, comp_metric_value, comp_metric_sf
FROM structure_comps WHERE lat IS NOT NULL AND implied_multiple IS NOT NULL AND fit_weight > 0 AND NOT is_synthetic AND verified;
```

Differences from a CSV: `profile_vec` is a Postgres `real[]` (pass it as a Python list); `dev_site_sales.cluster` is
each sale's stored segment (the same centroids); numeric columns arrive as `Decimal`, which the rules convert with
`float`. A lot can be valued only if it has a sale row with a location and buildable SF and a `lot_profiles` row
(about 7,100 lots); otherwise answer "this lot is not in our data yet".

## 5. Backend

Add `POST /lotwise/api/value` with JSON `{"bbl": "3024180001", "asking": {"fee": ..., "ground_lease": ..., "air_rights": ...},
"air_rights_sf": null}`: run the four queries, call `value_lot(...)` with `as_of = date.today()` and return its output
plus `{"bbl", "as_of"}`. Return 404 with a message when the lot is not covered. Add `GET /lotwise/api/examples` returning the
10 example lots (BBL, address, neighborhood, asking prices). No fitting and no evaluation code in the app.

## 6. Frontend

One page: address or BBL (toggle; an address becomes a BBL through NYC's GeoSearch), the three asking prices, an
optional air rights SF, and the 10 example buttons that fill the form. Results: for each of land sale, ground lease
and air rights, the estimate with its range and the verdict; the 5 comps with their weights.

## 7. Packaging

The Dockerfile must copy `model/` (next to `app.py`) into the image; `mockup/` stays out.

## 8. Test

```bash
curl -s -X POST localhost:5050/lotwise/api/value -H 'Content-Type: application/json' \
  -d '{"bbl":"3024180001","asking":{"fee":3240000,"ground_lease":70100,"air_rights":553000}}'
```

Expect (as of 2026-12-03): land value $2,491,626 at $455.92/BSF, above market; ground lease $66,722/yr, in line; air
rights $737,658, below market. `package/check_package.py` in this repo checks these files against the full engine
(30 lots: same segments, values within 0.01%).
