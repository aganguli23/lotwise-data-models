"""Check the packaged model against the full engine: for sample lots, package/valuation_rules.py (fed by the same SQL the
app uses, data_sql.py) must give the same land $/BSF, ground lease and air rights values as lotwise/engines/devsite.py.

  LOTWISE_DATABASE_URL=postgresql:///lotwise_simple .venv/bin/python package/check_package.py [--n 40]
"""
import argparse
import os
import random
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("LOTWISE_DATABASE_URL", "postgresql:///lotwise_simple")
import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

import data_sql  # noqa: E402
import valuation_rules as V  # noqa: E402
from lotwise import db  # noqa: E402
from lotwise.calibration import subject_from_sale  # noqa: E402
from lotwise.engines import devsite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--as-of", default=date.today().isoformat())
    a = ap.parse_args()
    as_of = date.fromisoformat(a.as_of)
    db.pool.open()
    cx = psycopg.connect(os.environ["LOTWISE_DATABASE_URL"], row_factory=dict_row)
    bbls = [r["bbl"] for r in cx.execute(data_sql.VALUABLE_LOTS_SQL).fetchall()]
    random.Random(7).shuffle(bbls)
    worst, n, segs = 0.0, 0, 0
    for bbl in bbls[: a.n]:
        data = data_sql.load(cx, bbl, as_of)
        if not data:
            continue
        pkg = V.value_lot(data["lot"], data["sales"], data["nta_levels"], data["structure_deals"], as_of)
        row = data["lot"]
        subj = subject_from_sale(row) | {"bldgarea": row.get("bldgarea"), "bbl": bbl}
        eng = {v["structure"]: v for v in devsite.value_devsite(subj, ["fee", "ground_lease", "air_rights"], as_of.isoformat())
               if not v.get("unavailable")}
        stored = db.one("SELECT cluster FROM lot_profiles WHERE bbl = %s", (bbl,))
        segs += stored and stored["cluster"] == V.M.segment(row["profile_vec"])
        for s in ("fee", "ground_lease", "air_rights"):
            if s in eng and pkg.get(s, {}).get("ok"):
                d = abs(pkg[s]["value"] - eng[s]["value"]) / max(eng[s]["value"], 1)
                worst = max(worst, d)
                if d > 1e-4:   # coefficients are exported rounded to 6 decimals
                    print(f"  MISMATCH {bbl} {s}: package {pkg[s]['value']:,} engine {eng[s]['value']:,}")
        n += 1
    print(f"{n} lots checked as of {as_of}: segment match {segs}/{n}, largest relative difference {worst:.2e}")
    raise SystemExit(0 if worst < 1e-4 and segs == n else 1)


if __name__ == "__main__":
    main()
