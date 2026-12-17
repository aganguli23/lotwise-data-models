# Training (runs on the Mac, never on the e2-micro)

One-time setup of the training venv (keeps CatBoost/torch out of the API):
```
cd lotwise/final/api
python3.11 -m venv ../models/.venv && ../models/.venv/bin/pip install -r requirements.txt -r ../models/requirements.txt
```
Pull the live DB first if the team entered data on the deployed admin (queues, press deals, calibrations, multiples):
```
gcloud compute ssh basic-test-web --zone us-east1-b --project rc-connect-page --command "sudo -u lotwise pg_dump -Fc lotwise" > /tmp/lotwise_live.dump
dropdb lotwise && createdb lotwise && pg_restore --no-owner -d lotwise /tmp/lotwise_live.dump
```

| Step | Command (from `api/`) | Result |
|---|---|---|
| 1. Comp picker | `../models/.venv/bin/python ../models/train_comp_ranker.py --dry-run` then `--activate` | `api/lotwise/model_store/comp_ranker.py` (pure Python) + registry `comp_ranker` kind=trained. Prints baseline vs trained valuation error on held-out recent sales. Labels: auto (how well a comp predicts the subject's actual $/BSF) + seller/team comp edits. |
| 2–3. Calibration | `.venv/bin/python ../models/calibrate_from_sales.py --year-from 2019` | reverse valuations of every sold development site → Admin › Calibration › per-NTA summary. Ground-lease / air-rights deals: Admin › Calibration workbench (structure selector) one by one. |
| 4. Multiples | Admin › NTA multiples, Structure factors | values the engine uses on the next valuation (history kept). Rerun step 1 after multiples change: comp $/BSF is NTA-normalized. |
| 5. Referral matcher | `../models/.venv/bin/python ../models/train_referral_matcher.py --dry-run` then `--activate` | needs ≥30 handoffs with outcomes (Admin › Referral partners › handoffs). |
| 6. Price forecast | `../models/.venv/bin/python ../models/train_price_forecast.py --dry-run` then `--activate` | `model_store/price_forecast.json`; Admin › Market trend shows it. Scaffold: tune window, architecture, blend weights. |

Then redeploy: `deploy/deploy.sh lotwise/final lotwise draft1` (ships code, model_store and the DB).
Feature list for the comp picker is `FEATURES` in `api/lotwise/engines/comps.py` (append only; retrain after changes).
