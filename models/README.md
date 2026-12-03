# Models (run on a Mac, outside the app)

The comp picker is a standalone model. These scripts read the comp database and write the files the app loads from
`api/lotwise/model_store/`. The app never trains anything.

One time setup of the training venv:
```
cd lotwise/final_simple/api
python3.11 -m venv ../models/.venv && ../models/.venv/bin/python -m pip install -r requirements.txt -r ../models/requirements.txt
```

| Step | Command (from `api/`) | Result |
|---|---|---|
| 1. Simple picker | `../models/.venv/bin/python ../models/train_simple_picker.py` then `--activate-if-better` | Fits k-means (12 market segments on 28 lot profile columns) and the regression weights (beta over 13 comp vs site Xs). Writes `model_store/simple_picker.json` and prints v1 vs 5 random comps on held-out sales with a Wilcoxon p value. Goes live only if it beats random. |
| 2. Fee calibration | `../models/.venv/bin/python ../models/fast_calibrate.py` | Re-values every completed sale as of its own date (vectorized and parallel, about 1 minute) and refits the NTA multiples. `--check-only` compares it to the live engine. |
| 3. Structure calibration | `.venv/bin/python -c "from lotwise import db, calibrate_v2 as K; db.pool.open(); K.backfill_structure(); K.calibrate_structures(); K.backtest_structures()"` | Air rights and ground lease multiples by NTA, plus backtests in Admin. |
| 4. Structure picker (optional) | `../models/.venv/bin/python ../models/train_structure_ranker.py --activate-if-better` | Linear weights for ordering up to 3 nearby same-structure deals, tested leave one out on real deals. |

Rerun step 1 after the multiples change, because comp $/BSF is NTA normalized. The Ys and Xs are listed in the main README.
