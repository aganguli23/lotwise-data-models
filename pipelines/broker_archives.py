"""More announced development site sales with their brokers, further back and denser (2026-12-14). Adds to broker_deals.py, same manners: robots.txt is obeyed, an honest
user agent, 3 s between requests to a host, sites that bar AI crawlers or need a subscription are left alone (Traded.co, Connect CRE, citybiz and Commercial Observer are read
from search results only).

  maps      sitemaps of the trade papers and brokers that allow it: every article whose address reads like a NYC development site sale goes to broker_queue
  serp      dated Google searches (SerpAPI) for the sources we only read as search results, by period and neighborhood
  iprg      every IPRG property page: the ones sold as development sites or buildable SF
  rosewood  Rosewood's closed transactions, kept only when the lot is one of our own development site sales (dev_sites_03)
  extract   reads the queue with a small model, sites side by side
  firms     one name per firm, buyers of firms that were bought, closed firms marked
  brokers   one search for each recent deal that names no firm
  sites     development sites only: a city permit on the lot or a source that plainly sells a site
  records   the city's sales records confirm a deal (same lot, price within 3%) and give the closing date where the article has none

  cd lotwise/final/api && PYTHONPATH=.:../pipelines:../pipelines/.cache/hist/lib ../models/.venv/bin/python ../pipelines/broker_archives.py maps serp iprg rosewood extract geocode firms brokers firms records sites dedupe tidy"""
import json
import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx
from psycopg.types.json import Jsonb

import broker_deals as B
from lotwise import db, property_lookup as PL

CACHE = B.APP / "pipelines" / ".cache" / "brokers"
B.MODEL = "claude-haiku-5-5"
NY = (r"brooklyn|manhattan|bronx|queens|staten-island|harlem|williamsburg|bushwick|greenpoint|bed-?stuy|bedford-stuy|crown-heights|flatbush|gowanus|park-slope|astoria|long-island-city|-lic-"
      r"|jamaica|flushing|rego-park|ridgewood|chelsea|tribeca|soho|-ues-|-uws-|upper-east|upper-west|lower-east|east-village|midtown|hudson-yards|mott-haven|concourse|fordham|inwood"
      r"|washington-heights|sunset-park|bay-ridge|coney-island|east-new-york|brownsville|red-hook|dumbo|nyc|new-york|far-rockaway|elmhurst|corona|woodside|canarsie|sheepshead|borough-park"
      r"|gravesend|clinton-hill|fort-greene|prospect|carroll-gardens|cobble-hill|boerum|nolita|noho|murray-hill|kips-bay|gramercy|financial-district|fidi|morrisania|melrose|hunts-point")
SITE = r"develop(?:ment|able|ers?)?-?(?:sites?|parcels?|lands?|opportun|assembl|lots?|propert)|dev-site|air-rights|buildable|assemblage|vacant-(?:lot|land|site|parcel)|land-sale|land-deal|-sites?-|parking-lot|development-rights|-parcel|-land-|-lots?-"
VERB = r"sell|sale|sold|arrang|broker|clos|acqui|buys?-|trade|purchas|snag|market|-deals?|million|-m-|\dm-|negotiat|handle|fetch|nab|pays?-|paid"
NOT = r"website|campsite|on-site|landlord|homesite|site-visit|site-plan|loan|refinanc|leases?-|leasing|permit|financ|-jobs|topping|groundbreak|breaks-ground|new-jersey|westchester|connecticut|long-island-(?!city)"
LOCAL = {"rew-online.com", "ripcony.com", "cignaturerealty.com"}             # papers and brokers that mostly cover the city: no place name needed
ARTICLES = LOCAL | {"rebusinessonline.com", "jll.com", "meridiancapital.com", "multihousingnews.com", "lee-associates.com", "bklyner.com"}


def step_maps():
    maps, n = json.loads((CACHE / "maps.json").read_text()), defaultdict(int)
    for d in ARTICLES:
        for u, mod in maps.get(d, {}).items():
            p = u.split(d, 1)[-1].lower() + "-"
            if not re.search(SITE, p) or not re.search(VERB, p) or re.search(NOT, p) or "attachment" in p or (d not in LOCAL and not re.search(NY, p)) or (d == "jll.com" and "/en-us/" not in p):
                continue
            db.run("INSERT INTO broker_queue (url, source, title, snippet, published, query, raw) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (url) DO NOTHING",
                   (u, d, p.strip("/-").split("/")[-1].replace("-", " "), None, None, "sitemap", Jsonb({"lastmod": mod})))
            n[d] += 1
    print("maps:", dict(n))


HOODS = {"Brooklyn": ["Williamsburg", "Bushwick", "Bedford-Stuyvesant", "Crown Heights", "Flatbush", "Gowanus", "Greenpoint", "East New York", "Sunset Park", "Coney Island", "Borough Park", "Downtown Brooklyn"],
         "Queens": ["Long Island City", "Astoria", "Jamaica", "Flushing", "Ridgewood", "Far Rockaway", "Elmhurst", "Rego Park"],
         "Bronx": ["Mott Haven", "Concourse", "Fordham", "Morris Heights", "Williamsbridge", "Soundview"],
         "Manhattan": ["Harlem", "Chelsea", "Upper East Side", "Midtown", "Lower East Side", "Washington Heights", "Financial District", "Upper West Side"], "Staten Island": ["St. George", "Stapleton"]}
PERIODS = [("01/01/2013", "12/31/2016"), ("01/01/2017", "12/31/2019"), ("01/01/2020", "12/31/2022"), ("01/01/2023", "12/31/2024"), ("01/01/2025", "12/31/2026")]


def searches() -> list[tuple[str, str, str]]:
    out = [(f'site:traded.co "development site" sold "{h}"', "01/01/2015", "12/31/2026") for hs in HOODS.values() for h in hs]
    out += [(f'site:traded.co "development site" sold "{b}"', *p) for b in HOODS for p in PERIODS[2:]]
    out += [(f'site:nyrej.com "development site" (sells OR sold OR arranges OR brokers) "{b}"', *p) for b in HOODS for p in PERIODS]
    out += [(f'site:commercialobserver.com "development site" (sells OR sold OR buys) "{b}"', *p) for b in ("Manhattan", "Brooklyn", "Queens", "Bronx") for p in PERIODS[1:]]
    out += [(f'site:connectcre.com "development site" (sold OR sale) "{b}"', "01/01/2017", "12/31/2026") for b in HOODS]
    out += [(f'"{f}" "development site" (sold OR "sale of") "New York" buildable', "01/01/2015", "12/31/2026") for f in
            ("Massey Knakal", "Eastern Consolidated", "Cushman & Wakefield", "Avison Young", "B6 Real Estate", "Newmark", "CBRE", "Kassin Sabbagh", "Bestreich Realty", "Highcap Group", "GFI Realty",
             "Modern Spaces", "Meridian Investment Sales", "RIPCO", "Matthews", "IPRG", "Marcus & Millichap", "Ariel Property Advisors", "TerraCRG", "JLL")]
    return out


def step_serp(most: int = 190):
    left = httpx.get("https://serpapi.com/account.json", params={"api_key": B.ENV["SERPAPI_API_KEY"]}, timeout=30).json()["total_searches_left"]
    done = {r["query"] for r in db.all("SELECT DISTINCT query FROM broker_queue")}
    todo = [q for q in searches() if f"{q[0]} {q[1]}" not in done][: max(0, min(most, left - 30))]          # 30 stay for the weekly refresh
    skip = {"nmrk.com", "modernspacesnyc.com", "bisnow.com", "globest.com", "brownstoner.com", "qns.com", "yieldpro.com", "facebook.com", "instagram.com", "linkedin.com", "loopnet.com", "crexi.com"}

    def one(q):
        try:
            r = httpx.get("https://serpapi.com/search.json", timeout=90, params={"engine": "google", "q": q[0], "num": 20, "hl": "en", "gl": "us", "tbs": f"cdr:1,cd_min:{q[1]},cd_max:{q[2]}",
                                                                                  "api_key": B.ENV["SERPAPI_API_KEY"]})
            r.raise_for_status()
            return q, r.json().get("organic_results", [])
        except httpx.HTTPError as e:
            return q, print("  search failed", q[0], type(e).__name__) or []
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, todo))
    n = defaultdict(int)
    for q, res in got:
        for r in res:
            url, text = r.get("link", ""), f"{r.get('title', '')} {r.get('snippet', '')}".lower()
            d = B.domain_of(url)
            if not url or d in skip or not re.search(r"development|dev site|buildable|bsf|air rights|vacant", text):
                continue
            hit = db.run("INSERT INTO broker_queue (url, source, title, snippet, published, query, raw) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (url) DO NOTHING RETURNING url",
                         (url, d, r.get("title"), r.get("snippet"), r.get("date"), f"{q[0]} {q[1]}", Jsonb(r)))
            n[d] += bool(hit)
    print("serp:", len(todo), "searches, new:", dict(sorted(n.items(), key=lambda t: -t[1])[:14]), "left", left - len(todo))


def step_iprg():
    """IPRG property pages sold as sites. The page must be typed Development, Land or Vacant, or call itself a development site in its first lines: apartment buildings that
    only mention leftover air rights are not sites. The address comes from the page's own link, the borough from the geocoder."""
    maps = json.loads((CACHE / "maps.json").read_text())
    old = {r["u"] for r in db.all("SELECT source_url u FROM broker_deals WHERE source = 'iprg.com' AND origin = 'broker_page'")}
    db.run("DELETE FROM broker_deals WHERE source = 'iprg.com' AND origin = 'broker_page'")
    n = 0
    for u in (sorted(old) or [u for u in maps["iprg.com"] if "/property/" in u]):
        html = B.polite_get(u) if B.allowed(u) else None
        t = B.page_text(html) if html else ""
        t = t[t.find("Back To All Properties") + 22: t.find("First name") if "First name" in t else 4000]
        kind, price = re.search(r"Type:\s*([A-Z][\w /-]{2,24}?)\s+(?:Sq|Units|Lot|Property|Zoning|Buildable|Price|BSF|Retail)", t), re.search(r"\$([\d,]{6,})", t)
        about = t[(t.find("Property Description") if "Property Description" in t else 0):][:700]
        if not price or not (kind and re.search(r"develop|land|vacant", kind[1], re.I) or re.search(r"development (?:site|opportunit|parcel)|vacant (?:lot|land)|development rights|air rights (?:sale|transfer)", about, re.I)):
            continue
        slug = u.rstrip("/").split("/")[-1]
        addr = re.sub(r"^(\d+)-(\d\d)-(?=\d)", r"\1-\2 ", slug) if re.match(r"\d+-\d\d-\d", slug) else slug
        hood = re.search(r"([A-Z][a-z][\w .'-]{2,30}?),\s*(?:,\s*)?(?:Brooklyn|Bronx|Manhattan|Queens|New York)", t[:300])
        sf = re.search(r"([\d,]{4,})\s*(?:\+/-\s*)?(?:buildable|BSF|ZFA)", t, re.I)
        B.upsert({"source_url": u, "source": "iprg.com", "origin": "broker_page", "address": addr.replace("-", " ", 9).title() if " " not in addr else addr.split(" ")[0] + " " + addr.split(" ", 1)[1].replace("-", " ").title(),
                  "neighborhood": hood[1].strip() if hood else None, "borough": None, "broker_firm": "Investment Property Realty Group", "sale_price": B.money(price[1]),
                  "buildable_sf": B.money(sf[1]) if sf else None, "notes": about[:280], "raw": {"url": u, "needs_record": True, "type": kind[1] if kind else None}})
        n += 1
    print("iprg:", n, "pages sold as sites")


def step_sites():
    """Development sites only. A deal stays when the city has a new building or demolition permit on its lot from 2 years before to 6 years after the sale, or when its source plainly
    sells a site (development site, vacant land, air rights, a building bought to be torn down), read by a small model 20 at a time. Everything else is marked unusable."""
    import universe_cre as UC
    UC.FROM = 2003
    pm, rows = UC.load_permits(), db.all("SELECT * FROM broker_deals")
    q = {r["url"]: r for r in db.all("SELECT url, title, snippet FROM broker_queue")}
    built = lambda r: r["bbl"] and any(not r["announced"] or -730 <= (d - r["announced"]).days <= 2190 for d, _ in pm.get(r["bbl"], []))  # noqa: E731
    schema = {"type": "object", "additionalProperties": False, "required": ["sites"], "properties": {"sites": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "site"], "properties": {"id": {"type": "integer"}, "site": {"type": "boolean"}}}}}}
    import anthropic
    client = anthropic.Anthropic(api_key=B.ENV["ANTHROPIC_API_KEY"])

    def ask(batch):
        text = "\n".join(json.dumps({"id": r["id"], "address": r["address"], "price": float(r["sale_price"] or 0), "buildable_sf": float(r["buildable_sf"] or 0), "notes": (r["notes"] or "")[:300],
                                     "headline": ((q.get(r["source_url"].split("#")[0]) or {}).get("title") or r["source_url"])[:160], "type": (r["raw"] or {}).get("type")}) for r in batch)
        m = client.messages.create(model=B.MODEL, max_tokens=3000, output_config={"format": {"type": "json_schema", "schema": schema}}, messages=[{"role": "user", "content":
            "Each line is a reported New York City property sale. Answer site = true only if what was sold is a development site: vacant land, a lot or building bought to build something new or sold on its "
            "buildable SF, or air rights / development rights. A building sold to be run as it is (apartments, offices, retail, hotel) is false even if it has some unused air rights. A site that was only "
            "listed, leased or financed is false. If it is unclear, false.\n\n" + text}])
        return {x["id"]: x["site"] for x in json.loads(next(b.text for b in m.content if b.type == "text"))["sites"]}
    with ThreadPoolExecutor(8) as ex:
        says = {k: v for d in ex.map(ask, [rows[i:i + 20] for i in range(0, len(rows), 20)]) for k, v in d.items()}
    n = defaultdict(int)
    for r in rows:
        permit, told = bool(built(r)), bool(says.get(r["id"]))
        why = "city permit and source" if permit and told else "source" if told else "city permit only" if permit and r["origin"] == "broker_page" else None      # a permit alone is enough only for a broker's own site page
        n[why or "not a site, dropped"] += 1
        db.run("UPDATE broker_deals SET usable = CASE WHEN %s THEN usable ELSE false END, raw = raw || %s WHERE id = %s", (why is not None, Jsonb({"site_check": why or "no", "permit": permit}), r["id"]))
    print("sites:", dict(n))


def step_rosewood():
    base, pages, rows = "https://www.rosewoodrg.com/closed-transactions", [], {}
    html = B.polite_get(base)
    key = re.search(r"\?([0-9a-f]+_page)=2", html or "")
    for p in range(1, 60):
        if p > 1:
            html = B.polite_get(f"{base}?{key[1]}={p}") if key else None
        got = re.findall(r'href="(/listings/[^"]+)".*?listing-head">(.*?)</h2>.*?class="price">(.*?)</p>.*?class="city">(.*?)</div>.*?class="state">(.*?)</div>', html or "", re.S)
        new = [g for g in got if g[0] not in rows]
        if not new:
            break
        rows.update({g[0]: g for g in new})
        pages.append(p)
    from html import unescape
    ny = [(u, unescape(a), B.money(pr), c.strip()) for u, a, pr, c, s in rows.values() if s.strip() == "NY" and B.money(pr)]
    sites = defaultdict(list)
    for r in db.all("SELECT primary_bbl b, sale_price::float8 p, sale_date d FROM dev_sites_03 WHERE exclude_reason IS NULL OR exclude_reason = 'early_permit'"):
        sites[round(r["p"])].append(r)
    prices = sorted(sites)
    import bisect

    def near(p):
        i, j = bisect.bisect_left(prices, p * .985), bisect.bisect_right(prices, p * 1.015)
        return [r for q in prices[i:j] for r in sites[q]]
    n = 0

    def one(x):
        u, a, p, c = x
        cand = near(p)
        if not cand or not re.search(r"\d", a):
            return None
        try:
            g = PL.geocode(f"{re.split(r' & | and |,', a)[0]}, {c}, NY")
        except httpx.HTTPError:
            return None
        hit = next((r for r in cand if g and g.get("bbl") == r["b"]), None)
        return (x, g, hit) if hit else None
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(one, ny):
            if res:
                (u, a, p, c), g, hit = res
                B.upsert({"source_url": "https://www.rosewoodrg.com" + u, "source": "rosewoodrg.com", "origin": "broker_page", "address": a.split(",")[0], "borough": g.get("borough"),
                          "broker_firm": "Rosewood Realty Group", "sale_price": p, "announced": hit["d"].isoformat(), "raw": {"url": u, "city_record": hit["d"].isoformat()}})
                n += 1
    print("rosewood:", len(rows), "closings on", len(pages), "pages,", len(ny), "in the city,", n, "on our development sites")


def step_extract():
    """The whole queue: one reader per site we fetch (each keeps its 3 s between pages), everything read from search results at once."""
    rows, by = db.all("SELECT * FROM broker_queue WHERE status = 'new' ORDER BY url"), defaultdict(list)
    for r in rows:
        by[B.domain_of(r["url"]) if B.allowed(r["url"]) else "search"].append(r)
    print("extract:", {k: len(v) for k, v in by.items()}, flush=True)

    def site(rs):
        for r in rs:
            B.extract_one("queue", r)
    with ThreadPoolExecutor(40) as ex:
        jobs = [ex.submit(site, v) for k, v in by.items() if k != "search"] + [ex.submit(site, by["search"][i::14]) for i in range(14)]
        for j in jobs:
            j.result()


def step_records():
    """Confirm and date deals from the city's sales records: same lot (or same block when the lot was merged), price within 3%. Broker pages that only list a property
    (raw.needs_record) are kept only when the record exists."""
    import universe_cre as UC
    want = db.all("SELECT id, bbl, sale_price::float8 p, announced, raw, notes FROM broker_deals WHERE bbl IS NOT NULL AND sale_price > 0")
    by = defaultdict(list)
    for s in UC.load_sales():
        by[s["bbl"][:6]].append((s["bbl"], s["d"], s["price"]))
    n = defaultdict(int)
    for r in want:
        c = [(abs((d - r["announced"]).days) if r["announced"] else 0, b != r["bbl"], -d.toordinal(), d) for b, d, p in by[r["bbl"][:6]] if abs(math.log(p / r["p"])) < .03]
        c = [x for x in c if not r["announced"] or x[0] <= 400]
        if c:
            d = min(c)[3]
            n["confirmed"] += 1
            n["dated"] += r["announced"] is None
            db.run("UPDATE broker_deals SET announced = coalesce(announced, %s), raw = raw || %s, updated_at = now() WHERE id = %s", (d, Jsonb({"city_record": d.isoformat()}), r["id"]))
        elif (r["raw"] or {}).get("needs_record"):
            db.run("UPDATE broker_deals SET usable = false, raw = raw || '{\"no_city_record\": true}' WHERE id = %s", (r["id"],))
            n["listing without a sale, dropped"] += 1
    print("records:", len(want), dict(n))


# one name per firm. The second group was bought, so the firm to call today is the buyer. The third no longer exists: its deals stay on record but are never recommended
FIRMS = [(r"investment property realty|\biprg\b", "Investment Property Realty Group"), (r"ariel", "Ariel Property Advisors"), (r"marcus\s*(&|and)\s*millichap", "Marcus & Millichap"), (r"^jll|jones lang|jll capital", "JLL"),
         (r"cushman", "Cushman & Wakefield"), (r"ripco", "RIPCO Real Estate"), (r"gfi", "GFI Realty Services"), (r"matthews", "Matthews"), (r"meridian", "Meridian Capital Group"), (r"newmark", "Newmark"), (r"cbre", "CBRE"),
         (r"terracrg", "TerraCRG"), (r"rosewood", "Rosewood Realty Group"), (r"avison", "Avison Young"), (r"highcap", "Highcap Group"), (r"compass", "Compass"), (r"^abs partners", "ABS Partners"), (r"kassin|\bksr\b", "Kassin Sabbagh Realty")]
BOUGHT = [(r"massey", "Cushman & Wakefield", "Massey Knakal"), (r"\bhff\b|hol+iday fenoglio", "JLL", "HFF"), (r"bestreich", "Investment Property Realty Group", "Bestreich Realty Group")]
GONE = r"eastern consolidated|\bcpex\b|besen|prudential douglas"
NOT_A_FIRM = r"^(development site|seller|buyer|owner|unknown|n/?a|none|zar property|cpp)$"


def firm_of(name: str | None) -> tuple[str | None, str | None]:
    """(firm to call today, what it was called then when that differs)"""
    n = (name or "").strip()
    if not n or re.match(NOT_A_FIRM, n, re.I):
        return None, None
    for pat, now, then in BOUGHT:
        if re.search(pat, n, re.I):
            return now, then
    for pat, now in FIRMS:
        if re.search(pat, n, re.I):
            return now, None
    return re.split(r"\s*;\s*", n)[0], None


def step_firms():
    """Tidy firm names, and give a deal that names only its brokers the firm those brokers are with in other deals (when there is just one)."""
    rows = db.all("SELECT id, broker_firm, named_brokers, announced, raw FROM broker_deals")
    who = defaultdict(lambda: defaultdict(int))
    names = lambda r: [x.strip().lower() for x in re.split(r";|,| and ", r["named_brokers"] or "") if len(x.split()) >= 2]  # noqa: E731
    for r in rows:
        now, then = firm_of((r["raw"] or {}).get("firm_as_written") or r["broker_firm"])
        r["now"], r["then"] = now, then
        for p in names(r):
            if now and not then:
                who[p][now] += 1
    n = 0
    for r in rows:
        if not r["now"]:
            c = {f for p in names(r) for f in who.get(p, {})}
            if len(c) == 1:
                r["now"] = c.pop()
                n += 1
        raw = {"firm_as_written": (r["raw"] or {}).get("firm_as_written") or r["broker_firm"]} | ({"firm_then": r["then"]} if r["then"] else {}) | ({"firm_closed": True} if r["now"] and re.search(GONE, r["now"], re.I) else {})
        db.run("UPDATE broker_deals SET broker_firm = %s, raw = raw || %s WHERE id = %s", (r["now"], Jsonb(raw), r["id"]))
    print("firms:", len({r["now"] for r in rows if r["now"]}), "names,", n, "deals given a firm by their brokers")


def step_brokers(most: int = 70):
    """One dated search for each recent deal that still has no firm: the search result then quotes the sentence that names the brokers."""
    left = httpx.get("https://serpapi.com/account.json", params={"api_key": B.ENV["SERPAPI_API_KEY"]}, timeout=30).json()["total_searches_left"]
    rows = db.all("""SELECT * FROM broker_deals WHERE broker_firm IS NULL AND lat IS NOT NULL AND sale_price > 500000 AND address ~ '[0-9]' AND NOT coalesce((raw->>'firm_searched')::bool, false)
                     ORDER BY coalesce(announced, '2021-01-01') DESC LIMIT %s""", (max(0, min(most, left - 30)),))
    n = 0

    def one(r):
        try:
            q = httpx.get("https://serpapi.com/search.json", timeout=90, params={"engine": "google", "q": f'"{r["address"]}" {r["borough"] or ""} development site sold broker represented seller', "num": 10, "hl": "en", "gl": "us",
                                                                                  "api_key": B.ENV["SERPAPI_API_KEY"]}).json().get("organic_results", [])
        except httpx.HTTPError:
            return
        text = "\n".join(f"{x.get('title')}. {x.get('snippet')} ({x.get('link')})" for x in q[:8])
        num_ = re.match(r"\d+", r["address"])
        for d in B.claude_extract(text, "several search results", f"search results about the sale of {r['address']}, {r['borough']} for ${float(r['sale_price']):,.0f}. Report only that one sale", "") if text and num_ else []:
            if d.get("broker_firm") and num_[0] in (d.get("address") or "") and (not d.get("sale_price") or abs(d["sale_price"] / float(r["sale_price"]) - 1) < .05):
                db.run("""UPDATE broker_deals SET broker_firm = %s, named_brokers = coalesce(named_brokers, %s), buildable_sf = coalesce(buildable_sf, %s), usable = true WHERE id = %s""",
                       (d["broker_firm"], d.get("named_brokers"), d.get("buildable_sf"), r["id"]))
                return 1
        return 0
    with ThreadPoolExecutor(4) as ex:
        n = sum(x or 0 for x in ex.map(one, rows))
    for r in rows:
        db.run("UPDATE broker_deals SET raw = raw || '{\"firm_searched\": true}' WHERE id = %s", (r["id"],))
    print("brokers:", len(rows), "deals searched,", n, "firms found")


def step_tidy():
    """Last pass: broker pages without a city permit must be typed as land or development, words of the street that slipped into the neighborhood go back, page boilerplate
    is cleared, and $/BSF figures that cannot be right are dropped (the sale stays)."""
    n = defaultdict(int)
    for r in db.all("SELECT * FROM broker_deals WHERE usable"):
        raw = r["raw"] or {}
        if r["origin"] == "broker_page" and not raw.get("permit") and not re.search(r"develop|land|vacant", raw.get("type") or "", re.I):
            db.run("UPDATE broker_deals SET usable = false, raw = raw || '{\"site_check\": \"no\"}' WHERE id = %s", (r["id"],))
            n["apartment or store pages dropped"] += 1
            continue
        m = re.match(r"((?:[A-Z]{2,}\s+)+)([A-Z][a-z].*)", r["neighborhood"] or "")
        if m:
            db.run("UPDATE broker_deals SET address = %s, neighborhood = %s WHERE id = %s", (f"{r['address']} {m[1].strip().title()}" if m[1].strip().lower() not in r["address"].lower() else r["address"], m[2], r["id"]))
            n["addresses repaired"] += 1
        if r["origin"] == "broker_page" and r["notes"]:
            db.run("UPDATE broker_deals SET notes = NULL WHERE id = %s", (r["id"],))
        if r["price_per_bsf"] and not 25 <= float(r["price_per_bsf"]) <= 2000:
            db.run("UPDATE broker_deals SET price_per_bsf = NULL, ppb_basis = NULL WHERE id = %s", (r["id"],))
            n["odd $/BSF cleared"] += 1
    u = db.one("SELECT count(*) n, count(announced) d, count(DISTINCT broker_firm) f, count(*) FILTER (WHERE NOT coalesce((raw->>'firm_closed')::bool, false)) c FROM broker_deals WHERE usable")
    print("tidy:", dict(n), "| usable", u["n"], "dated", u["d"], "firms", u["f"], "with a firm still in business", u["c"])


if __name__ == "__main__":
    db.pool.open()
    steps = {"maps": step_maps, "serp": step_serp, "iprg": step_iprg, "rosewood": step_rosewood, "extract": step_extract, "geocode": B.step_geocode, "records": step_records, "firms": step_firms, "brokers": step_brokers, "sites": step_sites, "dedupe": B.step_dedupe, "tidy": step_tidy}
    for a in sys.argv[1:]:
        steps[a]()
        sys.stdout.flush()
