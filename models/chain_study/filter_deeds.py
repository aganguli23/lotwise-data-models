"""Were the sales our price filters drop real market sales? (2026-12-16.) Looked up in the city's deed records (ACRIS open data API, never the document images): how much of the property changed hands, what kind of
deed it was, and whether buyer and seller share a name. Next to 600 random sales that we keep. Written before any result was seen.
A filter has this proof when at least a third of its dropped sales, and at least three times the share among kept ones, show one of: less than all of the property sold, a deed type that is not a normal sale
(correction, court order, tax, in lieu of foreclosure, memorandum), the same name on both sides. Saves err/factors/deeds.json (counts only, no names)."""
import json, os, random, re, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx, psycopg
OUT = Path(__file__).resolve().parents[2] / "pipelines/.cache/err/factors"; S = "https://data.cityofnewyork.us/resource/"; tok = next((l.split("=", 1)[1].strip().strip('"') for l in open(Path(__file__).resolve().parents[4] / ".env") if l.startswith("SOCRATA_APP_TOKEN=")), ""); cl = httpx.Client(timeout=90, headers={"X-App-Token": tok} if tok else {})
def get(ds, where, sel):
    out, off = [], 0
    while True:
        for k in range(5):
            try: r = cl.get(f"{S}{ds}.json", params={"$where": where, "$select": sel, "$limit": 50000, "$offset": off, "$order": ":id"}); r.raise_for_status(); break
            except Exception as e:
                if k == 4: raise
                time.sleep(3 * (k + 1))
        j = r.json(); out += j; off += 50000
        if len(j) < 50000: return out
def many(ds, wh, sel):
    with ThreadPoolExecutor(4) as ex: return [x for r in ex.map(lambda w: get(ds, w, sel), wh) for x in r]
def parts(x, n): return [x[i:i + n] for i in range(0, len(x), n)]
WORD = {"LLC", "INC", "CORP", "THE", "OF", "AND", "NY", "NEW", "YORK", "REALTY", "ASSOCIATES", "ASSOC", "PROPERTIES", "PROPERTY", "HOLDINGS", "HOLDING", "CO", "LP", "LTD", "GROUP", "DEVELOPMENT", "STREET", "ST", "AVENUE", "AVE", "AS", "TRUSTEE", "TRUST", "CITY", "ESTATE", "REAL", "MANAGEMENT", "PARTNERS", "EAST", "WEST", "NORTH", "SOUTH", "BROOKLYN", "QUEENS", "BRONX", "MANHATTAN", "JR", "EQUITIES", "CAPITAL", "ENTERPRISES", "COMPANY", "LIMITED", "PARTNERSHIP", "BANK", "L", "P", "C", "PLACE", "ROAD", "BLVD", "FIRST", "HOUSING", "FUND", "HOMES", "BUILDERS", "CONSTRUCTION", "CHURCH", "ET", "AL"}
def names(v): return {w for n in v for w in re.findall(r"[A-Z0-9]+", (n or "").upper().replace("L.L.C", "LLC")) if len(w) > 2 and w not in WORD}
def main():
    with psycopg.connect("dbname=lotwise") as c:
        q = "SELECT sale_id, primary_bbl, sale_date, sale_price, coalesce(exclude_reason, 'kept') FROM dev_sites_03 WHERE "; D = c.execute(q + "exclude_reason IN ('below_city_value','below_floor','repeat_resales')").fetchall(); Kp = c.execute(q + "usable_for_model AND NOT ppbsf_outlier ORDER BY sale_id").fetchall()
    random.seed(0); R = D + random.sample(Kp, 600); lots = sorted({r[1] for r in R}); L = many("8h5j-fqxa", [" OR ".join(f"(borough='{b[0]}' AND block='{int(b[1:6])}' AND lot='{int(b[6:])}')" for b in p) for p in parts(lots, 40)], "document_id,borough,block,lot,easement"); by = defaultdict(set)
    for x in L: by[f"{x['borough']}{int(x['block']):05d}{int(x['lot']):04d}"].add(x["document_id"])
    ids = sorted({d for s in by.values() for d in s}); print(len(R), "sales,", len(ids), "documents", flush=True); lo = "('" ; ms = many("bnx9-e6tj", ["document_id in" + "('" + "','".join(p) + "') AND document_amt > '0'" for p in parts(ids, 150)], "document_id,doc_type,document_date,document_amt,percent_trans"); M = {m["document_id"]: m for m in ms}
    hit = {}
    for sid, b, d, pr, why in R:
        best = [m for m in (M.get(x) for x in by[b]) if m and m.get("document_date") and abs(float(m.get("document_amt") or 0) - float(pr)) < 2 and abs((__import__("datetime").date.fromisoformat(m["document_date"][:10]) - d).days) <= 45 and not m["doc_type"].startswith(("MTGE", "AGMT", "AL&R", "ASST", "SAT"))]
        if best: hit[sid] = (why, min(best, key=lambda m: (not m["doc_type"].startswith("DEED"), m["document_id"])))
    P = many("636b-3b5g", ["document_id in" + "('" + "','".join(p) + "')" for p in parts(sorted({m["document_id"] for _, m in hit.values()}), 150)], "document_id,party_type,name"); pa = defaultdict(lambda: defaultdict(list))
    for x in P: pa[x["document_id"]][x["party_type"]].append(x.get("name"))
    n = defaultdict(lambda: defaultdict(int)); ty = defaultdict(lambda: defaultdict(int))
    for r in R: n[r[4]]["all"] += 1
    for why, m in hit.values():
        k = n[why]; k["found"] += 1; pc = float(m.get("percent_trans") or 0); part = 0 < pc < 99.5; odd = m["doc_type"] not in ("DEED", "DEEDO"); same = bool(names(pa[m["document_id"]]["1"]) & names(pa[m["document_id"]]["2"])); ty[why][m["doc_type"]] += 1
        k["part"] += part; k["odd deed"] += odd; k["same name"] += same; k["any"] += part or odd or same; k["percent given"] += pc > 0
    for w in n: print(w, {a: (b if a in ("all", "found") else f"{b} ({b/max(n[w]['found'],1):.0%})") for a, b in n[w].items()}, dict(ty[w]))
    json.dump({w: dict(v) | {"types": dict(ty[w])} for w, v in n.items()}, open(OUT / "deeds.json", "w"), indent=1)
if __name__ == "__main__": main()
