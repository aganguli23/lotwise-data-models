# Lotwise data and models (final_simple)

The data and models behind Lotwise's **final_simple** valuation service, without the web app. The deployed app lives in
its own repo ([aganguli23/PiPAIFall2026-002-5](https://github.com/aganguli23/PiPAIFall2026-002-5)); this repo holds what
it is built from, so the data and the models can be rebuilt, retrained and evaluated on their own.

Snapshot: 2026-12-03, the same data and models the deployed final_simple app runs on.

## What the models do

Lotwise values New York City development sites in dollars per buildable square foot ($/BSF).

1. **Land value ($/BSF).** Five comparable development-site sales are picked and weighted, and their weighted average
   $/BSF is the land value. No multiple is applied to it.
   - Comp universe: any NYC Department of Finance sale over $100K with a new building (NB) or demolition (DM) permit
     filed on the lot after the sale and before the valuation date. Junk sales are removed (condo unit and co-op share
     resales, piecemeal resales of one lot, same-day split deeds, prices under 10% of the borough median).
   - A comp must have sold in the 2 years before the valuation date, sit in the same borough within about 5 km, have
     25 ft or more of frontage and 0.5x to 2x the subject's frontage.
   - Picker (final_simple): k-means market segments as a gate, then a linear regression that sets comp weights to
     minimize $/BSF error (`models/train_simple_picker.py`, exported to `lotwise/model_store/simple_picker.json`).
2. **Air rights and ground lease.** Applied after land value, never scored for accuracy:
   - Air rights price per SF = land $/BSF x the air rights multiple (default 50%).
   - Ground lease year-1 rent = land value x the ground lease multiple (default 4%).
   - Each multiple is the default shifted by real Manhattan and Brooklyn deals (`data/structure-comps/`) with a ridge
     linear regression on lot features plus a neighborhood shift that spreads to adjacent neighborhoods, then hard
     capped at 20-75% (air rights) and 2-10% (ground lease). See `lotwise/calibrate_v2.py` (`structure_multiples_from`).
   - Nearby real deals within 1 mile and 2 years sway the result (`lotwise/engines/devsite.py`, `structure_per_unit`).

## Accuracy (held-out $/BSF only)

The newest sales (from 2024-12-13) are the test set; the picker trained only on older sales. Each test sale is valued
as of its own date and compared with its actual $/BSF (`models/eval_dollar_bsf.py`). Typical miss (median absolute
error) on 1,007 sales: **30.4%**, against 36.4% for 5 random comps.

## Layout

| Path | What it is |
|---|---|
| `data/tables/*.csv.gz` | Database tables: `dev_site_sales` (the comp universe, with `exclude_reason` for junk), `comp_features`, `lot_profiles` (360-factor lot profiles and PCA scores), `structure_comps`, `nta_structure_multiples`, `structure_factors`, `model_registry`, NTA polygons list and adjacency, FAR lookup, reference grids (ACS by tract, E-designations, crime, subway, pedestrian counts), `market_index` |
| `data/structure-comps/` | Real air rights and ground lease deals (ACRIS OCR review + Traded), audit workbooks, build scripts |
| `data/batch1/` | The original batch-1 development-site sales and lots |
| `data/reference/` | Zoning FAR lookup and zone codes |
| `db/schema.sql` | Postgres schema |
| `lotwise/` | The valuation engine the models need (comp rules, picker, calibration, structure multiples) |
| `lotwise/model_store/` | Trained models: `simple_picker.json`, `structure_ranker.py`, lot profile vocabulary and PCA |
| `models/` | Training and evaluation scripts |
| `pipelines/` | Data builds: universe, junk cleanup, lot profiles, structure comps load |
| `package/` | What the app receives: `lotwise_model.py` (the fitted model as plain numbers, written by `export_model.py`), `valuation_rules.py` (how it values a lot, and the asking price decision), `INTEGRATION.md` (instructions for the app). `data_sql.py` and `check_package.py` check the package against the full engine. |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r models/requirements.txt
cp .env.example .env            # only needed to rebuild from NYC Open Data
./load_tables.sh lotwise_simple # Postgres: schema + all tables
export LOTWISE_DATABASE_URL=postgresql:///lotwise_simple
cd models && ../.venv/bin/python train_simple_picker.py              # retrain the picker (add --activate-if-better to use it)
../.venv/bin/python eval_dollar_bsf.py --from 2024-12-13 --out preds.json   # held-out $/BSF accuracy
```

To repackage after retraining: `.venv/bin/python package/export_model.py`, then `package/check_package.py`.

No API keys, logins or user data are in this repo. Users, sessions, valuations and broker contacts stay in the app's
database only.
