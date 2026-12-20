"""Which broker firms a seller sees, in two steps.

1 Merit   every firm is ranked by its single most comparable past sale: miles apart, price gap, years ago, same borough. The four weights come from a logistic regression on pairs of past deals (models/brokers/pairs.py):
          what makes two sites likely to be sold by the same firm. How many deals a firm has plays no part.
2 No paid placement (2026-12-20). The list a seller sees is merit only and cannot be bought: no bid, plan or payment changes which firms are shown or their order.
          Brokers pay flat subscriptions for tools and data instead (a $250 a month platform tier with analytics and public-record lead lists, a $500 a month data marketplace with
          bidding on aggregated New York market data), and every firm gets the same profile and contact options. This keeps the page neutral under the CFPB's RESPA section 8
          advisory opinion on comparison platforms (2023) and avoids sharing commissions with an unlicensed party (NY Real Property Law 442)."""
import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path

from .. import db

STORE = Path(__file__).resolve().parents[1] / "model_store" / "broker_model.json"
TEN, SHOWN = 10, 3


@lru_cache(maxsize=1)
def model() -> dict:
    return json.loads(STORE.read_text())


def deals(today: date, bbl: str | None) -> list[dict]:
    """Deals of firms still in business. The site's own past sale is left out."""
    rows = db.all("""SELECT * FROM broker_deals WHERE usable AND lat IS NOT NULL AND sale_price > 0 AND broker_firm IS NOT NULL AND bbl IS DISTINCT FROM %s
                     AND NOT coalesce((raw->>'firm_closed')::bool, false) AND (announced IS NULL OR announced <= %s)""", (bbl, today))
    for r in rows:
        r["age"] = (today - r["announced"]).days / 365.25 if r["announced"] else 5.0
    return rows


def rank(lat: float, lon: float, borough: str | None, price: float | None, rows: list[dict]) -> list[dict]:
    """Every firm, best first: [{firm, deal (its most comparable one), km, match}]. price is what the whole site is worth, when known."""
    by, lp, w = {}, math.log(price) if price else None, model()["weights"]
    for r in rows:
        km = math.hypot((r["lat"] - lat) * 111.2, (r["lon"] - lon) * 84.3)
        gap = min(abs(math.log(float(r["sale_price"])) - lp), 3.0) if lp is not None else 1.0
        match = w[0] * math.log1p(km / 1.609) + w[1] * gap + w[2] * math.log1p(max(r["age"], 0)) + w[3] * (r["borough"] != borough)
        if r["broker_firm"] not in by or match > by[r["broker_firm"]]["match"]:
            by[r["broker_firm"]] = {"firm": r["broker_firm"], "deal": r, "km": km, "match": match}
    return sorted(by.values(), key=lambda f: -f["match"])


def place(order: list[dict], offers: list[dict] | None = None, seed: str = "") -> tuple[list[dict], list[dict]]:
    """(the three firms a seller sees, best match first) and an empty list. Merit only: offers and seed are ignored, so no payment can change the list."""
    return [{**f, "rank": n, "paid": None} for n, f in enumerate(order[:SHOWN], 1)], []
