"""v1 (final_simple as submitted, commit 1412a96): its saved k-means + regression picker's land $/BSF for every held-out sale
from 2024-12-13. Read only. Run from lotwise/final_simple/api:
  LOTWISE_DATABASE_URL=postgresql:///lotwise_simple PYTHONPATH=.:../models ../models/.venv/bin/python \
      ../../final/models/eval_v2/v1_preds.py ../../final/models/eval_v2/v1_preds.json"""
import json
import sys
from datetime import date

import numpy as np

import fast_calibrate as FC
import train_simple_picker as T

cut = (date(2024, 12, 13) - date(2000, 1, 1)).days
A = FC.load()
m = json.loads((T.MODEL_STORE / "simple_picker.json").read_text())
beta, mu, sd = (np.array(m[k]) for k in ("beta", "pair_mean", "pair_std"))
qs = [q for q in T.build_queries(A, A["cluster"].copy(), m["cluster_order"], 8) if q["day"] >= cut]
out = {}
for q in qs:
    s = -((q["Z"] - mu) / sd) @ beta
    o = np.argsort(-s, kind="stable")[:5]
    w = np.exp(s[o] - s[o].max())
    w /= w.sum()
    out[str(A["sale_id"][q["i"]])] = {"pred": float(np.exp((w * q["y"][o]).sum())), "actual": float(np.exp(q["t"]))}
json.dump({"model": m["version"], "from": "2024-12-13", "preds": out}, open(sys.argv[1], "w"))
print(len(out), "v1 predictions")
