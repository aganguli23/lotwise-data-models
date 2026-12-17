"""Announced NYC development site sales with their brokers (2026-12-10): the data behind "Brokers who sold sites like yours".

Steps (all on the Mac; the table is migrated to the e2-micro with deploy/migrate_mvp_data.sh):
  seed      load the hand-collected CSV (~/Downloads/nyc_development_site_sales_comps.csv, or --csv)
  discover  one "channel" per source: Google results through SerpAPI (site:<domain>, development site sales, last 2 years)
  extract   read each new article and pull the deal fields with Claude (JSON schema output). Full pages are fetched only
            where the site's robots.txt allows this crawler. Traded.co (Cloudflare bot check), Connect CRE and citybiz
            (robots.txt bars Claude crawlers) and Commercial Observer (paywall) are read from the search result's title and
            snippet only: their pages are never fetched.
  geocode   address -> BBL, lat/lon (NYC GeoSearch) -> NTA; computes $/BSF where price and buildable SF are both given
  dedupe    the same sale reported by several sources keeps one usable row

  cd lotwise/final/api && PYTHONPATH=. ../models/.venv/bin/python ../pipelines/broker_deals.py --steps seed,discover,extract,geocode,dedupe
Polite by design: an honest user agent, robots.txt checked per URL, 3 s between requests to the same host."""
import argparse
import csv
import json
import math
import os
import re
import sys
import threading
import time
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from html import unescape
from pathlib import Path
from urllib.parse import urlparse

import anthropic
import httpx
from psycopg.types.json import Jsonb

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "api"))
from lotwise import db, property_lookup as PL  # noqa: E402

# lotwise.config loads the master and API-local .env files before these values are read.
ENV = {key: os.environ.get(key, "") for key in ("ANTHROPIC_API_KEY", "SERPAPI_API_KEY")}

UA = "LotwiseDealScanner/1.0 (+https://35.211.113.29/lotwise/)"
MODEL = "claude-opus-5-5"
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
# domain -> (fetch the article page?, query per borough?)
CHANNELS = {
    "nyrej.com": (True, True), "marcusmillichap.com": (True, True), "jll.com": (True, False), "matthews.com": (True, False),
    "avisonyoung.us": (True, False), "arielpa.nyc": (True, False), "terracrg.com": (True, False), "ripcony.com": (True, False),
    "traded.co": (False, True), "connectcre.com": (False, True), "citybiz.co": (False, False), "commercialobserver.com": (False, False),
}
SNIPPET_ONLY = {d for d, (fetch, _) in CHANNELS.items() if not fetch}
http = httpx.Client(timeout=30, headers={"User-Agent": UA}, follow_redirects=True)
_robots: dict[str, urllib.robotparser.RobotFileParser] = {}
_last_hit: dict[str, float] = {}


def domain_of(url: str) -> str:
    return re.sub(r"^www\.", "", urlparse(url).netloc.lower())


def allowed(url: str) -> bool:
    d = domain_of(url)
    if d in SNIPPET_ONLY:
        return False
    host = urlparse(url).netloc
    if host not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = http.get(f"https://{host}/robots.txt")
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            elif r.status_code == 404:
                # A confirmed missing robots.txt has no rules; transient/server errors do not.
                rp.parse([])
            else:
                rp.parse(["User-agent: *", "Disallow: /"])
        except httpx.HTTPError:
            rp.parse(["User-agent: *", "Disallow: /"])
        _robots[host] = rp
    return _robots[host].can_fetch(UA, url)


_host_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def polite_get(url: str) -> str | None:
    host = urlparse(url).netloc
    with _locks_guard:
        lock = _host_locks.setdefault(host, threading.Lock())
    with lock:                                  # one request at a time per host, 3 s apart, even with worker threads
        wait = 3 - (time.time() - _last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        _last_hit[host] = time.time()
    try:
        r = http.get(url)
        return r.text if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


def page_text(html: str) -> str:
    s = re.sub(r"<(script|style|noscript|svg|nav|footer|header)\b.*?</\1>", " ", html, flags=re.S | re.I)
    s = unescape(re.sub(r"<[^>]+>", " ", s))
    return re.sub(r"\s+", " ", s).strip()


def article_body(text: str) -> str:
    """The press release itself: from the first sentence that mentions a sale or a dollar amount, about 6,000 characters.
    Navigation and footers are what gets left out, never the release."""
    m = re.search(r"[^.]{0,300}(\$\s?\d|\bsold\b|\bsale of\b|\barrang|\bnegotiat|\bclosed\b)", text, re.I)
    start = max(0, m.start() - 200) if m else 0
    return text[start:start + 6000]


# ---------------------------------------------------------------- Claude extraction
num = {"type": ["number", "null"]}
txt = {"type": ["string", "null"]}
DEAL = {"type": "object", "additionalProperties": False,
        "required": ["address", "borough", "neighborhood", "sale_price", "price_per_bsf", "buildable_sf", "lot_sf", "zoning",
                     "broker_firm", "named_brokers", "announced", "notes"],
        "properties": {"address": txt, "borough": txt, "neighborhood": txt, "sale_price": num, "price_per_bsf": num,
                       "buildable_sf": num, "lot_sf": num, "zoning": txt, "broker_firm": txt, "named_brokers": txt,
                       "announced": txt, "notes": txt}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["deals"],
          "properties": {"deals": {"type": "array", "items": DEAL}}}
PROMPT = """Below is a real estate news item ({kind}). List every closed SALE of a development site in New York City it reports
(a lot or building bought to build something new, including sites sold with air rights). Leave out leases, financings,
listings or sites still on the market, building sales that are not development sites, and anything outside the five boroughs.
For each sale give: street address (as written), borough, neighborhood, sale price in dollars, price per buildable SF if stated,
buildable SF (zoning floor area; the as-of-right figure if both as-of-right and bonus are given), lot SF, zoning district,
the brokerage firm that arranged the sale, the named brokers ("; " between names), the announcement or closing date as
YYYY-MM-DD if the text gives it, and a short note (for example "includes 6,000 SF of air rights", "two lots", "represented
the buyer"). Use null for anything the text does not state. Return {{"deals": []}} if it reports no such sale.

Source URL: {url}
Published: {published}

{text}"""
_client = None


def claude_extract(text: str, url: str, kind: str, published: str = "") -> list[dict]:
    global _client
    _client = _client or anthropic.Anthropic(api_key=ENV["ANTHROPIC_API_KEY"])
    r = _client.beta.messages.create(
        model=MODEL, max_tokens=4000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(kind=kind, url=url, published=published or "unknown", text=text)}])
    if r.stop_reason == "refusal":
        return []
    body = next((b.text for b in r.content if b.type == "text"), "")
    return json.loads(body).get("deals", []) if body else []


# ---------------------------------------------------------------- steps
def upsert(row: dict):
    cols = ["source_url", "source", "origin", "address", "borough", "neighborhood", "broker_firm", "named_brokers", "sale_price",
            "price_per_bsf", "ppb_basis", "buildable_sf", "lot_sf", "zoning", "announced", "notes", "raw"]
    vals = [row.get(c) for c in cols]
    vals[-1] = Jsonb(row.get("raw") or {})
    db.run(f"""INSERT INTO broker_deals ({", ".join(cols)}) VALUES ({", ".join(["%s"] * len(cols))})
               ON CONFLICT (source_url) DO UPDATE SET {", ".join(f"{c} = coalesce(EXCLUDED.{c}, broker_deals.{c})" for c in cols[1:])},
               updated_at = now()""", vals)


def money(v) -> float | None:
    match = re.fullmatch(r"\s*\$?\s*((?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)\s*([kmb])?\s*", str(v or ""), re.I)
    if not match:
        return None
    amount = float(match.group(1).replace(",", ""))
    multiplier = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get((match.group(2) or "").lower(), 1)
    return amount * multiplier


def step_seed(path: Path):
    n = 0
    for r in csv.DictReader(open(path)):
        if not r.get("address"):
            continue
        url = r["source_url"].strip()
        # several CSV rows can share one article (a release covering two sites): key each by url + address
        upsert({"source_url": f"{url}#{re.sub(r'[^a-z0-9]+', '-', r['address'].lower()).strip('-')}", "source": domain_of(url),
                "origin": "seed_csv", "address": r["address"], "borough": r["borough"] or None, "neighborhood": r["neighborhood"] or None,
                "broker_firm": r["broker_firm"] or None, "named_brokers": r["named_brokers"] or None, "sale_price": money(r["sale_price"]),
                "price_per_bsf": money(r["price_per_bsf"]), "ppb_basis": r["ppb_basis"] or None,
                "buildable_sf": money(r["buildable_sf"]), "lot_sf": money(re.sub(r"\(.*?\)", "", r["lot_sf"] or "")) if "acre" not in (r["lot_sf"] or "") else None,
                "zoning": r["zoning"] or None, "announced": r["announced"] or None, "notes": r["notes"] or None,
                "raw": {"csv": r, "article_url": url}})
        n += 1
    print(f"seed: {n} rows from {path.name}")


def serp(q: str) -> list[dict]:
    since = (date.today() - timedelta(days=730)).strftime("%m/%d/%Y")
    r = httpx.get("https://serpapi.com/search.json", timeout=60, params={
        "engine": "google", "q": q, "num": 10, "hl": "en", "gl": "us", "tbs": f"cdr:1,cd_min:{since}",
        "api_key": ENV["SERPAPI_API_KEY"]})
    r.raise_for_status()
    return r.json().get("organic_results", [])


def step_discover(max_queries: int):
    seen = {r["source_url"].split("#")[0] for r in db.all("SELECT source_url FROM broker_deals")}
    seen |= {r["url"] for r in db.all("SELECT raw->>'url' url FROM broker_queue")} if db.one(
        "SELECT to_regclass('broker_queue') t")["t"] else set()
    db.run("""CREATE TABLE IF NOT EXISTS broker_queue (url text PRIMARY KEY, source text, title text, snippet text, published text,
              query text, status text NOT NULL DEFAULT 'new', raw jsonb, found_at timestamptz NOT NULL DEFAULT now())""")
    queries = []
    for d, (_, per_boro) in CHANNELS.items():
        for b in (BOROUGHS if per_boro else [None]):
            queries.append(f'site:{d} "development site" (sale OR sells OR sold OR arranges) ' + (f'"{b}"' if b else '"New York"'))
    used = 0
    for q in queries[:max_queries]:
        try:
            res = serp(q)
        except httpx.HTTPError as e:
            print("  search failed:", q, e)
            continue
        used += 1
        new = 0
        for r in res:
            url = r.get("link", "")
            text = f"{r.get('title', '')} {r.get('snippet', '')}".lower()
            if not url or url in seen or not re.search(r"development|dev site|buildable|bsf|air rights", text):
                continue
            seen.add(url)
            db.run("""INSERT INTO broker_queue (url, source, title, snippet, published, query, raw) VALUES (%s,%s,%s,%s,%s,%s,%s)
                      ON CONFLICT (url) DO NOTHING""",
                   (url, domain_of(url), r.get("title"), r.get("snippet"), r.get("date"), q, Jsonb(r)))
            new += 1
        print(f"  {new:2d} new  {q}")
    print(f"discover: {used} searches")


def step_extract(limit: int):
    rows = db.all("SELECT * FROM broker_queue WHERE status = 'new' ORDER BY found_at LIMIT %s", (limit,))
    # seed rows from sources we may fetch get their article read too (fills dates and fields the CSV left blank)
    seeds = db.all("""SELECT DISTINCT raw->>'article_url' url FROM broker_deals WHERE origin = 'seed_csv'
                      AND (announced IS NULL OR buildable_sf IS NULL OR sale_price IS NULL) AND NOT coalesce((raw->>'seed_read')::bool, false)""")
    jobs = [("queue", r) for r in rows] + [("seed", {"url": s["url"]}) for s in seeds]
    print(f"extract: {len(rows)} queued articles, {len(seeds)} seed articles", flush=True)
    with ThreadPoolExecutor(6) as ex:                       # Claude calls dominate; fetches stay polite per host
        list(ex.map(lambda j: extract_one(*j), jobs))


def extract_one(kind: str, r: dict):
    url = r["url"]
    if allowed(url):
        html = polite_get(url)
        text, how = (article_body(page_text(html)), "article") if html else (None, None)
    else:
        text, how = None, None
    if not text and kind == "queue":
        text, how = f"{r.get('title') or ''}. {r.get('snippet') or ''}", "search_snippet"
    if not text:
        if kind == "seed":
            db.run("UPDATE broker_deals SET raw = raw || '{\"seed_read\": true}' WHERE raw->>'article_url' = %s", (url,))
        return
    try:
        deals = claude_extract(text, url, "full article" if how == "article" else "search result title and snippet only",
                               r.get("published") or "")
    except (anthropic.APIError, json.JSONDecodeError) as e:
        print("  extract failed:", url, e)
        return
    if kind == "seed":
        fill_seed(url, deals)
        return
    for i, d in enumerate(deals):
        upsert({**d, "source_url": url if len(deals) == 1 else f"{url}#{i + 1}", "source": domain_of(url), "origin": how,
                "ppb_basis": "reported" if d.get("price_per_bsf") else None, "announced": clean_date(d.get("announced")),
                "raw": {"url": url, "title": r.get("title"), "published": r.get("published"), "extracted": d}})
    db.run("UPDATE broker_queue SET status = %s WHERE url = %s", ("done" if deals else "no_sale", url))
    print(f"  {len(deals)} deal(s)  {how:14s} {url[:100]}", flush=True)


def clean_date(s) -> str | None:
    if isinstance(s, date):                   # rows read back from the table hold real dates
        return s.isoformat()
    if not isinstance(s, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        return None


def fill_seed(url: str, deals: list[dict]):
    rows = db.all("SELECT id, address FROM broker_deals WHERE raw->>'article_url' = %s", (url,))
    for row in rows:
        num_ = re.match(r"\s*([\d-]+)", row["address"] or "")
        hit = next((d for d in deals if num_ and d.get("address") and num_.group(1).split("-")[0] in d["address"]), deals[0] if len(deals) == 1 else None)
        if hit:
            db.run("""UPDATE broker_deals SET announced = coalesce(announced, %s), buildable_sf = coalesce(buildable_sf, %s),
                      sale_price = coalesce(sale_price, %s), lot_sf = coalesce(lot_sf, %s), zoning = coalesce(zoning, %s),
                      named_brokers = coalesce(named_brokers, %s), updated_at = now() WHERE id = %s""",
                      (clean_date(hit.get("announced")), hit.get("buildable_sf"), hit.get("sale_price"), hit.get("lot_sf"),
                       hit.get("zoning"), hit.get("named_brokers"), row["id"]))
    db.run("UPDATE broker_deals SET raw = raw || '{\"seed_read\": true}' WHERE raw->>'article_url' = %s", (url,))
    print(f"  seed  {len(deals)} deal(s) read  {url[:100]}")


def step_geocode():
    rows = db.all("SELECT id, address, borough, sale_price, buildable_sf, price_per_bsf FROM broker_deals WHERE lat IS NULL AND address IS NOT NULL")
    for r in rows:
        a = re.sub(r"\(.*?\)|address not in snippet", "", r["address"], flags=re.I)
        a = re.split(r"\s*(?:&|\band\b|,)\s*", a)[0].strip()          # first address of an assemblage
        if r["borough"] != "Queens":                                   # "544-550 Union St" -> "544 Union St" (Queens keeps 28-04)
            a = re.sub(r"^(\d+)-\d+\b", r"\1", a)
        g = None
        if re.search(r"\d", a):
            try:
                g = PL.geocode(f"{a}, {r['borough'] or ''}, NY")
            except httpx.HTTPError:
                g = None
        if not g or not g.get("lat"):
            db.run("UPDATE broker_deals SET usable = false, raw = raw || '{\"geocode\": \"failed\"}' WHERE id = %s", (r["id"],))
            continue
        nta = PL.nta_for_point(g["lat"], g["lon"]) or {}
        ppb = r["price_per_bsf"]
        basis = None
        if not ppb and r["sale_price"] and r["buildable_sf"]:
            ppb, basis = round(float(r["sale_price"]) / float(r["buildable_sf"])), "computed"
        db.run("""UPDATE broker_deals SET bbl = %s, lat = %s, lon = %s, nta_code = %s, borough = coalesce(borough, %s),
                  price_per_bsf = coalesce(price_per_bsf, %s), ppb_basis = coalesce(ppb_basis, %s), updated_at = now() WHERE id = %s""",
               (g.get("bbl"), g["lat"], g["lon"], nta.get("nta_code"), g.get("borough"), ppb, basis, r["id"]))
    print(f"geocode: {len(rows)} rows")


def step_dedupe():
    """Same sale from several sources: same lot (or within 60 m) and price within 3%. Keep the row with the most fields,
    preferring the hand-collected CSV, and flag the rest unusable. Also drop rows with no broker firm (nothing to recommend),
    no location or no price (listings, not sales)."""
    rows = db.all("SELECT * FROM broker_deals WHERE usable AND lat IS NOT NULL ORDER BY (origin = 'seed_csv') DESC, id")
    keep: list[dict] = []
    filled = lambda r: sum(r.get(k) is not None for k in ("sale_price", "buildable_sf", "price_per_bsf", "announced", "named_brokers"))  # noqa: E731
    for r in rows:
        twin = next((k for k in keep if same_transaction(r, k)), None)
        if twin:
            loser, winner = (r, twin) if filled(twin) >= filled(r) or twin["origin"] == "seed_csv" else (twin, r)
            db.run("UPDATE broker_deals SET usable = false, raw = raw || %s WHERE id = %s", (Jsonb({"duplicate_of": winner["id"]}), loser["id"]))
            if winner is r:
                keep[keep.index(twin)] = r
            continue
        keep.append(r)
    db.run("UPDATE broker_deals SET usable = false WHERE usable AND (broker_firm IS NULL OR broker_firm = '')")
    # a deal is only useful as "sold a site like yours" with a place on the map and a price
    db.run("UPDATE broker_deals SET usable = false WHERE usable AND (lat IS NULL OR (sale_price IS NULL AND price_per_bsf IS NULL))")
    n = db.one("SELECT count(*) n, count(*) FILTER (WHERE usable) u FROM broker_deals")
    print(f"dedupe: {n['n']} rows, {n['u']} usable")


def same_transaction(a: dict, b: dict) -> bool:
    same_site = bool(a.get("bbl") and a["bbl"] == b.get("bbl")) or (
        math.hypot((a["lat"] - b["lat"]) * 111000, (a["lon"] - b["lon"]) * 84000) < 60
    )
    if not same_site:
        return False

    price_a, price_b = a.get("sale_price"), b.get("sale_price")
    if price_a and price_b and abs(float(price_a) / float(price_b) - 1) >= 0.03:
        return False

    date_a, date_b = clean_date(a.get("announced")), clean_date(b.get("announced"))
    if date_a and date_b and abs((date.fromisoformat(date_a) - date.fromisoformat(date_b)).days) > 365:
        return False
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="seed,discover,extract,geocode,dedupe")
    ap.add_argument("--csv", default=str(Path.home() / "Downloads" / "nyc_development_site_sales_comps.csv"))
    ap.add_argument("--max-queries", type=int, default=40)
    ap.add_argument("--limit", type=int, default=400)
    a = ap.parse_args()
    db.pool.open()
    for s in a.steps.split(","):
        {"seed": lambda: step_seed(Path(a.csv)), "discover": lambda: step_discover(a.max_queries), "extract": lambda: step_extract(a.limit),
         "geocode": step_geocode, "dedupe": step_dedupe}[s]()
