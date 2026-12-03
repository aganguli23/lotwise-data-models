"""Batch reverse valuations of development-site sales that already happened (the input for setting NTA multiples).
Each sale is valued only against comps that sold before it; results land in calibration_runs and show up in
Admin -> Calibration workbench -> per-NTA summary, where the team reviews and sets multiples (never automatic).

  cd lotwise/final/api && .venv/bin/python ../models/calibrate_from_sales.py --year-from 2019 [--nta BK0202] [--redo]
"""
import argparse

from _common import open_db

db = open_db()
from lotwise.calibration import reverse_from_sale  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--year-from", type=int, default=2019)
ap.add_argument("--nta")
ap.add_argument("--redo", action="store_true", help="delete earlier batch runs first")
a = ap.parse_args()
if a.redo:
    db.run("DELETE FROM calibration_runs WHERE notes = 'batch from sold development-site comps'")
rows = db.all("""SELECT * FROM dev_site_sales s LEFT JOIN comp_features f USING (sale_id)
                 WHERE usable_for_model AND NOT ppbsf_outlier AND lat IS NOT NULL AND sale_year >= %s
                   AND (%s::text IS NULL OR nta_code = %s)
                   AND NOT EXISTS (SELECT 1 FROM calibration_runs c WHERE c.subject->>'sale_id' = s.sale_id)
                 ORDER BY sale_date""", (a.year_from, a.nta, a.nta))
done = 0
for i, r in enumerate(rows, 1):
    if reverse_from_sale(r, "batch"):
        done += 1
    if i % 100 == 0:
        print(f"{i}/{len(rows)}", flush=True)
print(f"calibration runs added: {done}")
