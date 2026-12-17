"""Deals of firms we hardly know (2026-12-16): one dated search per firm and angle, then the usual steps of broker_archives.py read and check them. Same manners: robots.txt obeyed, honest user agent, 3 s a host.

  cd lotwise/final/api && PYTHONPATH=.:../pipelines:../pipelines/.cache/hist/lib ../models/.venv/bin/python ../pipelines/broker_firm_search.py 60"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx
from psycopg.types.json import Jsonb

import broker_deals as B
from lotwise import db

FIRMS = {"Invictus Property Advisors": 6, "SERHANT commercial": 5, "BKREA": 5, "B6 Real Estate Advisors": 2, "Avison Young": 2, "RIPCO Real Estate": 2, "Newmark": 2, "CBRE": 2, "Highcap Group": 2, "Matthews Real Estate": 2, "Meridian Investment Sales": 2,
         "Rosewood Realty Group": 2, "GFI Realty": 2, "Lee & Associates NYC": 1, "Compass commercial": 2, "KZA Realty": 1, "Bestreich Realty": 1, "HPNY": 1, "ABS Partners": 1, "Douglas Elliman commercial": 1, "Corcoran commercial": 1, "Brown Harris Stevens commercial": 1,
         "Kidder Mathews": 1, "Northgate Real Estate Group": 1, "Pinnacle Realty New York": 1, "Denham Wolf": 1, "Alpha Realty": 2, "Goodman Kushner": 1, "Besen Partners": 1}
ANGLES = ('"{f}" development site sold Brooklyn OR Manhattan OR Queens', '"{f}" arranges sale development site New York City', '"{f}" closes sale buildable square feet', '"{f}" air rights OR assemblage sold Manhattan', '"{f}" vacant land sale Bronx OR Queens OR Brooklyn',
          '"{f}" sold "development site" represented seller 2025 OR 2026 OR 2024')


def main(most):
    left = httpx.get("https://serpapi.com/account.json", params={"api_key": B.ENV["SERPAPI_API_KEY"]}, timeout=30).json()["total_searches_left"]
    seen = {r["u"] for r in db.all("SELECT split_part(source_url, '#', 1) u FROM broker_deals UNION SELECT url FROM broker_queue")}
    qs = [(f, a.format(f=f)) for f, n in FIRMS.items() for a in ANGLES[:n]][:min(most, max(0, left - 30))]
    print("searches left", left, "| using", len(qs))

    def one(t):
        try:
            return t, httpx.get("https://serpapi.com/search.json", timeout=90, params={"engine": "google", "q": t[1], "num": 10, "hl": "en", "gl": "us", "api_key": B.ENV["SERPAPI_API_KEY"]}).json().get("organic_results", [])
        except httpx.HTTPError:
            return t, []
    got = {}
    with ThreadPoolExecutor(5) as ex:
        for (f, q), res in ex.map(one, qs):
            for r in res:
                u, text = r.get("link", ""), f"{r.get('title', '')} {r.get('snippet', '')}"
                if not u or u in seen or re.search(r"\.pdf|linkedin|facebook|instagram|youtube|loopnet|crexi|zillow", u) or not re.search(r"develop|dev site|buildable|bsf|air rights|vacant|assembl|parcel|land", text, re.I) or not re.search(r"s(?:old|ale|ells)|clos|arrang|trade|acqui", text, re.I):
                    continue
                seen.add(u); got[f] = got.get(f, 0) + 1
                db.run("INSERT INTO broker_queue (url, source, title, snippet, published, query, raw) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (url) DO NOTHING", (u, B.domain_of(u), r.get("title"), r.get("snippet"), r.get("date"), q, Jsonb(r)))
    print("new pages to read:", sum(got.values()), got)


if __name__ == "__main__":
    db.pool.open(); main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
