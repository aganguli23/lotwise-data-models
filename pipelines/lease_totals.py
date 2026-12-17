"""Ground lease deals on the total value of the lease (2026-12-14). ACRIS records what transfer tax is figured on: the present value of the whole rent stream. That recorded amount is
now the deal's price, instead of a first year rent worked out from it with an assumed length, rate and flat rent. Run after loading structure comps:
  cd lotwise/final/api && PYTHONPATH=. .venv/bin/python ../pipelines/lease_totals.py
Two kinds of deals have no such amount and are turned into one: a stated yearly rent (present value of level rent), and Traded's 99 year totals, which are not discounted."""
import json
import os
from pathlib import Path

from lotwise import db

SRC = Path(os.environ.get("LEASE_JSON") or Path(__file__).resolve().parents[2] / "data-structure-comps" / "lotwise_structure_comps_mn_bk_v5.json")


def annuity(rate: float, years: float) -> float:
    return (1 - (1 + rate) ** -years) / rate


def lease_total(x: dict) -> tuple[str, float]:
    """(where the amount comes from, total value of the lease) for one ground lease of the comps file"""
    rate, years = float(x.get("pv_discount_rate_assumed") or 0.04), float(x.get("pv_term_years") or 99)
    price, rent = float(x.get("price") or 0), float(x.get("implied_yr1_rent_flat") or x.get("comp_metric_value") or 0)
    if "traded" in x["source"]:
        return "undiscounted_total", rent * annuity(rate, years)
    return ("recorded", price) if price > 0 else ("from_stated_rent", rent * annuity(rate, years))


def main():
    d = json.loads(SRC.read_text())
    n = {"recorded": 0, "from_stated_rent": 0, "undiscounted_total": 0}
    db.pool.open()
    for x in d if isinstance(d, list) else d["comps"]:
        if x["structure"] != "ground_lease" or str(x.get("is_synthetic")) == "True":
            continue
        how, total = lease_total(x)
        sf = float(x["comp_metric_sf"] or 0)
        if not total or not sf:
            continue
        hit = db.run("""UPDATE structure_comps SET price = %s, comp_metric_value = %s, price_per_sf = %s,
                          notes = 'GL price = total value of the lease (present value of all rent), sf = lot BSF. ' || coalesce(detail->>'notes', ''),
                          detail = detail || %s WHERE source_ref = %s AND structure = 'ground_lease' AND NOT is_synthetic RETURNING id""",
                     (round(total), round(total), round(total / sf, 4), db.J({"lease_total_source": how}), x["comp_id"]))
        n[how] += bool(hit)
    print("ground leases now on total lease value:", n)


if __name__ == "__main__":
    main()
