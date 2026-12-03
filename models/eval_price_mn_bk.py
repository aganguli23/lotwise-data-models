"""Price accuracy of this app's live engine on held-out Manhattan + Brooklyn development-site sales.

Each test sale is valued the way the app values a site: comps picked by this app's live picker (final: CatBoost ranker,
final_simple: k-means gate + regression weights) from sales before the sale date, own lot excluded, 5 comps, 2 years.
predicted fee $/BSF = comps base x the NTA multiple. Two NTA multiples are reported:
  pre   multiples refit only on sales before --from (no test sale feeds its own multiple: the honest number)
  live  the multiples in the database (fit on every sale, so test sales leak into them a little)
Sales the engine cannot value with 5 comps in the 2-year window are skipped, as calibration does.

  cd lotwise/<app>/api && LOTWISE_DATABASE_URL=postgresql:///<db> PYTHONPATH=. \
      ../models/.venv/bin/python ../models/eval_price_mn_bk.py --from 2025-01-01 --out preds.json
Then compare the two apps with final/models/compare_price_accuracy.py.
"""
import argparse
import json
import multiprocessing as mp

from lotwise import db
from lotwise.calibrate_v2 import fee_implied, fee_multiples_from
from lotwise.calibration import subject_from_sale
from lotwise.engines import devsite

SQL = """SELECT s.*, f.ped_count FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
         WHERE s.usable_for_model AND NOT s.ppbsf_outlier AND s.lat IS NOT NULL AND s.nta_code IS NOT NULL
           AND s.first_permit_date IS NOT NULL AND s.borough_name IN ('Manhattan', 'Brooklyn') AND s.sale_date >= %s
         ORDER BY s.sale_date, s.sale_id"""


def _value(rows):
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
    from lotwise.config import DATABASE_URL
    db.pool = ConnectionPool(DATABASE_URL, min_size=1, max_size=2, kwargs={"row_factory": dict_row})   # a fresh pool per worker
    out = []
    for r in rows:
        subj = subject_from_sale(r)
        f = devsite.fee_ppbsf(subj, str(r["sale_date"]), exclude_bbl=subj["bbl"])
        ok = len(f["chosen"]) >= 5 and not f["meta"]["window_widened"] and f["base"]
        out.append({"sale_id": r["sale_id"], "borough": r["borough_name"], "nta_code": r["nta_code"], "sale_date": str(r["sale_date"]),
                    "actual": float(r["price_per_bsf"]), "base": f["base"], "live_mult": f["nta_multiple"], "ok": bool(ok),
                    "comps": [c["sale_id"] for c in f["chosen"]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(2, mp.cpu_count() - 1))
    a = ap.parse_args()
    db.pool.open()
    ranker = db.one("SELECT version, kind FROM model_registry WHERE name = 'comp_ranker'")
    pre = {k: v["multiple"] for k, v in fee_multiples_from(fee_implied(2018, before=a.start)).items()}
    rows = db.all(SQL, (a.start,))
    db.pool.close()
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(_value, [rows[i::a.workers] for i in range(a.workers)])
    preds = sorted((p for part in parts for p in part), key=lambda p: (p["sale_date"], p["sale_id"]))
    for p in preds:
        p["pre_mult"] = pre.get(p["nta_code"], 1.0)
        p["pred_pre"] = p["base"] * p["pre_mult"] if p["base"] else None
        p["pred_live"] = p["base"] * p["live_mult"] if p["base"] else None
    json.dump({"from": a.start, "comp_ranker": ranker, "sales": len(rows), "valued": sum(p["ok"] for p in preds), "preds": preds},
              open(a.out, "w"), indent=1, default=str)
    print(f"{len(rows)} MN+BK test sales from {a.start}, {sum(p['ok'] for p in preds)} valued with 5 comps; ranker {ranker}")


if __name__ == "__main__":
    main()
