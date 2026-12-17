"""Which broker firms a seller sees, in two steps.

1 Merit   every firm is ranked by its single most comparable past sale: miles apart, price gap, years ago, same borough. The four weights come from a logistic regression on pairs of past deals (models/brokers/pairs.py):
          what makes two sites likely to be sold by the same firm. How many deals a firm has plays no part.
2 Paid    (2026-12-16, a lottery since 2026-12-17) two groups with one slot each, filled by a draw weighted by monthly bid: a firm's chance is its share of the bids in the draw, so a higher bid
          raises the odds but never guarantees the spot. A firm must already be in the first TEN for the site, so money cannot bring in a firm that does not fit. The draw is seeded by the lot and the
          month, so a seller sees the same firms all month. Bids are paid on top of the broker plan.
          group 1  its winners are the first considered for the three spots on the page. Merit fills the rest
          group 2  among the three shown, its winner is the first considered for the top spot
          A paid spot is always marked Sponsored.

The bids of the demo (broker_bids.demo) are made up and only used when a page asks for the demo. No real firm has bid."""
import hashlib
import json
import math
import random
from datetime import date
from functools import lru_cache
from pathlib import Path

from .. import db

STORE = Path(__file__).resolve().parents[1] / "model_store" / "broker_model.json"
TEN, SHOWN = 10, 3
SLOTS = {1: 1, 2: 1}                  # winners in each group
FLOOR = {1: 250, 2: 500}              # lowest monthly bid, in dollars. Group 1 starts at the partner plan price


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


def bids(demo: bool = False) -> list[dict]:
    return db.all("SELECT firm, grp, monthly_bid::float8 bid, assume_fit FROM broker_bids WHERE active AND demo = %s", (demo,))


def place(order: list[dict], offers: list[dict], seed: str = "") -> tuple[list[dict], list[dict]]:
    """(the three firms a seller sees, first one on top, each with paid = None, "spot" or "top") and (every bid with its chance and how it ended).
    seed: the lot and the month, so the same draw comes out every time the page is opened that month."""
    at = {f["firm"]: n for n, f in enumerate(order, 1)}
    fits = {f["firm"] for f in order[:TEN]} | {o["firm"] for o in offers if o.get("assume_fit") and o["firm"] in at}
    rng = random.Random(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "big"))
    chance: dict = {}

    def draw(g, pool):                                                  # one slot: each firm in the draw wins with probability bid / all bids in the draw
        inn = sorted((o for o in offers if o["grp"] == g and o["bid"] >= FLOOR[g] and o["firm"] in pool), key=lambda o: (-o["bid"], at[o["firm"]]))
        total = sum(o["bid"] for o in inn)
        for o in inn:
            chance[(o["firm"], g)] = o["bid"] / total
        if not inn:
            return []
        x, acc = rng.random() * total, 0.0
        for o in inn:
            acc += o["bid"]
            if x < acc:
                return [o["firm"]]
        return [inn[-1]["firm"]]
    won1 = draw(1, fits)
    names = set((won1 + [f["firm"] for f in order if f["firm"] not in won1])[:SHOWN])
    won2 = draw(2, names)
    shown = sorted((f for f in order if f["firm"] in names), key=lambda f: (won2.index(f["firm"]) if f["firm"] in won2 else len(won2), at[f["firm"]]))
    out = []
    for o in sorted(offers, key=lambda o: (o["grp"], -o["bid"])):
        f, g = o["firm"], o["grp"]
        why = "won" if f in (won1 if g == 1 else won2) else "below the lowest bid" if o["bid"] < FLOOR[g] else "not in the top 10 for this site" if f not in fits else "not among the three shown" if g == 2 and f not in names else "not drawn"
        out.append({"firm": f, "group": g, "bid": o["bid"], "chance": round(chance.get((f, g), 0.0), 4), "result": why, "rank": at.get(f)})
    return [{**f, "rank": at[f["firm"]], "paid": "top" if f["firm"] in won2 else "spot" if f["firm"] in won1 else None} for f in shown], out
