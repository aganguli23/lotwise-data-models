"""What the city's deed records say about every sale in the list (2026-12-16), so sales that were never an ordinary deal are left out for what they are, never for how well we price them.
Source: the ACRIS datasets on NYC Open Data (master bnx9-e6tj, legals 8h5j-fqxa, parties 636b-3b5g), through the city's API. The ACRIS website and the scanned documents are never touched.
Per sale: the deed type, the share of the property sold, whether a name is on both sides, and what kind of party sold and bought. No names are stored.
Writes pipelines/data/deed_facts.json {sale id: {...}, or null when no record matches}. Looks up only sales it does not have yet and saves as it goes. Run it after universe_cre.py, then run universe_cre.py again."""
import json, re, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import httpx, psycopg
OUT = Path(__file__).resolve().parent / "data"; OUT.mkdir(exist_ok=True); S = "https://data.cityofnewyork.us/resource/"
tok = next((l.split("=", 1)[1].strip().strip('"') for l in open(Path(__file__).resolve().parents[3] / ".env") if l.startswith("SOCRATA_APP_TOKEN=")), ""); cl = httpx.Client(timeout=90, headers={"X-App-Token": tok} if tok else {})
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
KIND = {"bank": r"\bBANK\b|MORTGAGE|SAVINGS|\bFSB\b|FEDERAL NATIONAL|FANNIE|FREDDIE|WELLS FARGO|LOAN SERV", "government": r"CITY OF NEW YORK|STATE OF NEW YORK|UNITED STATES|HOUSING AUTHORITY|SECRETARY OF|COMMISSIONER|DEPARTMENT|DORMITORY AUTH|URBAN DEVELOPMENT CORP|TRANSIT AUTH",
        "charity": r"CHURCH|TEMPLE|CONGREG|FOUNDATION|DIOCESE|MOSQUE|SYNAG|HOSPITAL|UNIVERS|MINISTR|SOCIETY|HOUSING DEVELOPMENT FUND|HDFC", "court": r"REFEREE|RECEIVER|BANKRUPT|TRUSTEE IN"}
def kind(v): s = " | ".join((x or "").upper() for x in v); return [k for k, p in KIND.items() if re.search(p, s)]
def problem(v):
    """why a sale was not an ordinary deal, or None. Only a sale of part of the property: those really are priced differently (typical miss twice that of ordinary sales, p under 0.001). Shared names, transfer tax filings,
    government, charity and court sales were tried too and are not proven to differ, so they stay (models/chain/deed_round.py, 2026-12-16)"""
    return "part of the property" if v and 0 < v["share"] < 99.5 else None
def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "_03"; f = OUT / "deed_facts.json"; done = json.loads(f.read_text()) if f.exists() else {}
    with psycopg.connect("dbname=lotwise") as c: R = [r for r in c.execute(f"SELECT sale_id, primary_bbl, sale_date, sale_price FROM dev_sites{tag} WHERE usable_for_model ORDER BY sale_id").fetchall() if r[0] not in done]
    print(len(R), "sales to look up", flush=True)
    for n, P in enumerate(parts(R, 800)):
        by = defaultdict(set)
        for x in many("8h5j-fqxa", [" OR ".join(f"(borough='{b[0]}' AND block='{int(b[1:6])}' AND lot='{int(b[6:])}')" for b in p) for p in parts(sorted({r[1] for r in P}), 40)], "document_id,borough,block,lot"): by[f"{x['borough']}{int(x['block']):05d}{int(x['lot']):04d}"].add(x["document_id"])
        M = {m["document_id"]: m for m in many("bnx9-e6tj", ["document_id in('" + "','".join(p) + "') AND document_amt > '0'" for p in parts(sorted({d for s in by.values() for d in s}), 150)], "document_id,doc_type,document_date,document_amt,percent_trans")}; hit = {}
        for sid, b, d, pr in P:
            best = [m for m in (M.get(x) for x in by[b]) if m and m.get("document_date") and abs(float(m.get("document_amt") or 0) - float(pr)) < 2 and abs((date.fromisoformat(m["document_date"][:10]) - d).days) <= 45 and not m["doc_type"].startswith(("MTGE", "AGMT", "AL&R", "ASST", "SAT"))]
            if best: hit[sid] = min(best, key=lambda m: (not m["doc_type"].startswith("DEED"), m["document_id"]))
        pa = defaultdict(lambda: defaultdict(list))
        for x in many("636b-3b5g", ["document_id in('" + "','".join(p) + "')" for p in parts(sorted({m["document_id"] for m in hit.values()}), 150)], "document_id,party_type,name"): pa[x["document_id"]][x["party_type"]].append(x.get("name"))
        for sid, *_ in P:
            m = hit.get(sid); a = pa[m["document_id"]] if m else None; done[sid] = m and {"type": m["doc_type"], "share": float(m.get("percent_trans") or 0), "same": bool(names(a["1"]) & names(a["2"])), "seller": kind(a["1"]), "buyer": kind(a["2"])}
        f.write_text(json.dumps(done)); print((n + 1) * 800, flush=True)
    print(Counter(problem(v) or ("no matching record" if not v else "ordinary") for v in done.values()).most_common()); print("DONE")
if __name__ == "__main__": main()
