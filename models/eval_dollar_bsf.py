"""The accuracy standard: held-out $/BSF error of this app's fee estimate (2026-12-03).

Test set: every cleaned development-site sale dated on or after --from (the newest sales; --from is set to the later of
the two pickers' test-period starts, so neither picker trained on a test sale). Each test sale is valued as the app values
a lot on that date: a picker chooses 5 comps sold in the 2 years before (same rules as engines.devsite, through the fast
path that is identity-checked against it), the comps are normalized by their own fee multiples, and the base is scaled by
the subject lot's fee multiple. The multiples (BYM2 area part + lot part) are refit on sales before --from only, two
passes, with the same picker, so no test sale feeds a multiple. Multiples are used, never scored on their own.

--picker live    the app's active picker
--picker hand    the hand-weighted similarity score alone
--picker random  random 5 comps; --draws independent draws are kept per sale (pred_draws), compared as the mean error

  cd lotwise/<app>/api && LOTWISE_DATABASE_URL=postgresql:///<db> PYTHONPATH=.:../models \\
      ../models/.venv/bin/python ../models/eval_dollar_bsf.py --from 2024-12-19 --out preds.json [--picker hand]
Compare apps and pickers with final/models/compare_dollar_bsf.py."""
import argparse
import json
import multiprocessing as mp
from datetime import date

import numpy as np

import fast_calibrate as FC
from _common import open_db

db = open_db()
from lotwise import calibrate_v2 as K  # noqa: E402
from lotwise.engines import comps as C, params  # noqa: E402
from lotwise.engines.ranker import BASELINE_WEIGHTS  # noqa: E402


def _work(idx):
    return [(i, FC.fee_base(i)) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(2, mp.cpu_count() - 1))
    ap.add_argument("--picker", choices=["live", "hand", "random"], default="live")
    ap.add_argument("--draws", type=int, default=10)
    a = ap.parse_args()
    A = FC.load()
    picker = db.one("SELECT version, kind FROM model_registry WHERE name = 'comp_ranker'")
    if a.picker == "hand":
        w = np.array([BASELINE_WEIGHTS.get(k, 0.0) for k in C.FEATURES])
        FC.OVERRIDE.update({"scorer": lambda X: X @ w, "version": "baseline-similarity-v1"})
        picker = {"version": "baseline-similarity-v1", "kind": "baseline"}
    elif a.picker == "random":
        FC.OVERRIDE.update({"scorer": (lambda r: lambda X: r.random(len(X)))(np.random.default_rng(0)), "version": "random"})
        picker = {"version": "random", "kind": "random"}
    mults, lm = {}, None                       # no multiple on land $/BSF: the estimate is the comps' weighted average
    cut = date.fromisoformat(a.start)
    test = [i for i, r in enumerate(A["rows"]) if r["sale_date"] >= cut and r["nta_code"] and r["first_permit_date"]]
    FC._init(A, params.setting("comp_rules"), mults, lm)
    for d in sorted({int(A["day"][i]) for i in test}):
        FC.G["levels"].setdefault(d, FC.nta_levels_for(A, d))
    draws = a.draws if a.picker == "random" else 1
    runs = []
    for d in range(draws):
        if a.picker == "random":
            FC.G["scorer"] = (lambda r: lambda X: r.random(len(X)))(np.random.default_rng(100 + d))
        with mp.get_context("fork").Pool(a.workers) as pool:
            runs.append(dict(x for part in pool.map(_work, [test[j::a.workers] for j in range(a.workers)]) for x in part))
    preds = []
    for i in test:
        r, b = A["rows"][i], runs[0].get(i)
        ok = bool(b and b[0] and not b[2])
        mult = 1.0
        p = {"sale_id": r["sale_id"], "borough": r["borough_name"], "nta_code": r["nta_code"],
             "sale_date": str(r["sale_date"]), "actual": float(r["price_per_bsf"]), "ok": ok,
             "base": b[0] if b else None, "multiple": round(mult, 4), "pred": b[0] * mult if ok else None}
        if draws > 1:
            p["pred_draws"] = [run[i][0] * mult if run.get(i) and run[i][0] and not run[i][2] else None for run in runs]
            p["ok"] = all(x is not None for x in p["pred_draws"])
        preds.append(p)
    json.dump({"from": a.start, "picker": picker, "sales": len(test), "valued": sum(p["ok"] for p in preds),
               "multiples": "none: land $/BSF is the comps' weighted average", "preds": preds}, open(a.out, "w"), indent=1, default=str)
    print(f"{len(test)} test sales from {a.start}, {sum(p['ok'] for p in preds)} valued; picker {picker}")


if __name__ == "__main__":
    main()
