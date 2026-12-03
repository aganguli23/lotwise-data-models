"""Clean junk sales out of the development-site comp universe (2026-12-03).

The universe rule (a DOF sale over $100K followed by an NB or DM permit on the lot) also admits sales that are not site
sales: condo-unit and co-op-share resales on a lot that later got a permit, priced against the whole lot's BSF, so they
show $0.20-$6/BSF. This step marks them not usable (usable_for_model = false) with a reason in exclude_reason:

  condo_unit_class     building class at sale is a condo unit (R*)
  condo_lot            the lot is a condo unit or condo billing lot (lot number 1001-7599)
  coop_resale          co-op or shared-lot class (C6, C8, D0, D4, A8) and the lot sold 2+ times within 24 months
  repeat_resales       the lot sold 3+ times within 24 months and this sale is under 50% of that lot's top $/BSF there
  same_day_split       2 or more sales of the same lot on the same day (one deal split into partial deeds)
  below_floor          $/BSF under 10% of its borough's median over the 2 years before (what is left of the above)

Idempotent: rows this step excluded before are restored first, then the rules run again. Never touches rows the
universe build itself marked unusable.

  cd lotwise/<app>/api && ../models/.venv/bin/python ../pipelines/clean_universe.py --db postgresql:///<db>
"""
import argparse

import psycopg

JUNK_CLASS = r"^(C6|C8|D0|D4|A8)"

RULES = [
    ("condo_unit_class", "coalesce(s.bldgclass_at_sale, '') ~ '^R[0-9A-Z]'"),
    ("condo_lot", "s.primary_bbl ~ '^[0-9]{10}$' AND right(s.primary_bbl, 4)::int BETWEEN 1001 AND 7599"),
    ("coop_resale", """coalesce(s.bldgclass_at_sale, '') ~ %(junk)s AND (SELECT count(*) FROM dev_site_sales t
                         WHERE t.primary_bbl = s.primary_bbl AND t.sale_date BETWEEN s.sale_date - 730 AND s.sale_date + 730) >= 2"""),
    ("repeat_resales", """(SELECT count(*) FROM dev_site_sales t WHERE t.primary_bbl = s.primary_bbl
                             AND t.sale_date BETWEEN s.sale_date - 730 AND s.sale_date + 730) >= 3
                          AND s.price_per_bsf < 0.5 * (SELECT max(t.price_per_bsf) FROM dev_site_sales t WHERE t.primary_bbl = s.primary_bbl
                             AND t.sale_date BETWEEN s.sale_date - 730 AND s.sale_date + 730)"""),
    ("same_day_split", """(SELECT count(*) FROM dev_site_sales t WHERE t.primary_bbl = s.primary_bbl
                             AND t.sale_date = s.sale_date) >= 2"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    a = ap.parse_args()
    with psycopg.connect(a.db, autocommit=True) as cx:
        restored = cx.execute("""UPDATE dev_site_sales SET usable_for_model = true, exclude_reason = NULL
                                 WHERE exclude_reason IS NOT NULL RETURNING 1""").rowcount
        before = cx.execute("SELECT count(*) FROM dev_site_sales WHERE usable_for_model").fetchone()[0]
        print(f"restored {restored} rows excluded by an earlier run; {before} usable before cleaning")
        for reason, cond in RULES:
            n = cx.execute(f"""UPDATE dev_site_sales s SET usable_for_model = false, exclude_reason = %(r)s
                               WHERE s.usable_for_model AND s.primary_bbl IS NOT NULL AND {cond} RETURNING 1""",
                           {"r": reason, "junk": JUNK_CLASS}).rowcount
            print(f"  {reason:20s} {n}")
        n = cx.execute("""UPDATE dev_site_sales s SET usable_for_model = false, exclude_reason = 'below_floor'
                          WHERE s.usable_for_model AND s.price_per_bsf < 0.1 * (
                              SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY t.price_per_bsf) FROM dev_site_sales t
                              WHERE t.usable_for_model AND t.borough_name = s.borough_name
                                AND t.sale_date < s.sale_date AND t.sale_date >= s.sale_date - interval '2 years')
                          RETURNING 1""").rowcount
        print(f"  {'below_floor':20s} {n}")
        after = cx.execute("SELECT count(*) FROM dev_site_sales WHERE usable_for_model").fetchone()[0]
        by = cx.execute("""SELECT borough_name, count(*) FILTER (WHERE exclude_reason IS NOT NULL), count(*) FILTER (WHERE usable_for_model)
                           FROM dev_site_sales GROUP BY 1 ORDER BY 1""").fetchall()
        print(f"usable after cleaning: {after} ({before - after} removed)")
        for b, x, u in by:
            print(f"  {b:14s} removed {x:5d}  usable {u}")


if __name__ == "__main__":
    main()
