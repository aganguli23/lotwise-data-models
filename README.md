# Lotwise: data and models

The model behind https://35.211.113.29/lotwise/ (app code: https://github.com/aganguli23/PiPAIFall2026-002-5). Lotwise prices New York development land per buildable square foot from real past sales, and prices air rights, ground leases and the brokers to call from that land value.

The earlier simple model (k-means segments and a regression comp picker) is kept on the `final-simple` branch.

## What is here

| Folder | What |
|---|---|
| `models/chain/` | Training of the land model: `chain.py` (layers 1 to 4), `blend.py` (the 3.5 and 10.5 year copies), `ship.py` (writes the trained model), `handover.py`, `history_check.py`. Inputs allowed per layer in `universe.json` |
| `models/chain_study/` | Every test behind the design: factor study, layer ablation, baselines (`linear_picker.py`, 8 closest, random, city assessments), window and step 4 studies |
| `models/brokers/` | Broker ranking: `pairs.py` (logistic regression on 48,657 pairs of deals) |
| `models/areas/` | Shared training base: sale universe, fundamentals, yearly walk-forward |
| `pipelines/` | Data building: development site sales matched to permits (`universe_cre.py`, `deed_facts.py`), broker deals, professionals |
| `engine/engines/` | The live engine the app runs: `land.py` (land value), `devsite.py` (land, air rights, ground lease), `brokers.py` (merit-only broker ranking) |
| `engine/model_store/` | The trained models: `land_model.json` and one file per year in `years/`, `broker_model.json` |
| `data/` | Exports of the tables the models use: 16,689 development site sales, 263 air rights and ground lease deals, 214 neighborhood multiples, 914 broker deals, 190 appraisers and environmental firms |
| `db/schema.sql` | The database schema |
| `docs/Lotwise_Factor_Study.docx` | Every input, the research or test behind it, and what was thrown out |

## The land model

| Layer | Plain question | X | Y |
|---|---|---|---|
| 1 Fundamentals | What should a lot like this sell for on its own facts? | 147 lot facts as known 90 days before the sale | log price per buildable SF |
| 2 Evidence | Is this past sale a fair guide to the owner's price? | 43 facts about the sale, mostly its price against its own facts | how far off it would be as a comp |
| 3 Adjustment | What would that sale have fetched as the owner's lot? | layer 1 gap between lot and sale | the lot's real price (one learned share, 0.81 and 0.73) |
| 4 Selection | Which 4 to 8 sales count? | trust, layer 1 gap, years, distance | same target, fitted with layer 3. The picked sales count equally |

Two copies of all four layers are trained on the last 3.5 and the last 10.5 years and averaged before sales are picked. Comps: same borough, within 1.5 miles and 5 years, frontage of 25 ft or more, and a new building or demolition permit within 2 years of the sale. Fewer than 4 usable sales gives no value. Retrained every October, phased in 25% a month from November to February.

**Backtest**, 2,863 sales from 2016 to 2024, each valued only by models trained on earlier sales, with fixed-length rolling windows. Inputs and settings were chosen on 2003 to 2015 sales.

| Method | Median miss | Within 25% |
|---|---|---|
| Lotwise | 28.1% | 45% |
| Linear regression comp picker | 32.7% | 39% |
| 8 closest comps | 36.5% | 35% |
| City assessments, level corrected | 59.7% | 21% |

## Other models

| Model | Method | Result |
|---|---|---|
| Air rights | BYM2 spatial model on 114 deals, blended with up to 3 nearby deals | median miss 24%, against 40% for a flat 50% of land value |
| Ground lease | BYM2 spatial model on 132 deals (total recorded lease value) | median miss 59%, against 61% for a flat 60% |
| Range | quantile regression on the spread, gap and copy disagreement of the picked sales | held 69% of later sales, target 67% |
| Broker ranking | logistic regression on pairs of deals; each firm ranked by its closest match | the real broker is in the top 3 for 65% of 193 past sales |

No paid placement: the broker list a seller sees is merit only, and no payment changes who is shown or the order. Brokers pay flat subscriptions instead: $250 a month for the platform tier (analytics and public-record lead lists) or $500 a month for the data marketplace (bidding on aggregated New York market data).

## Run

Training runs on a Mac with Python 3.11, CatBoost and the database built by `pipelines/`. See `models/README.md` and the app repo's README for the full commands.
