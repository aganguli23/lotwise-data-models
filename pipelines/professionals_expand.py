"""About 100 appraisal firms and 100 environmental firms for "Who to call" (2026-12-16), from official lists instead of loose web searches.

  appraisers     New York State's license roll (data.ny.gov 3nr4-s9yt): every business in the five boroughs with a state certified general appraiser, the license
                 needed to appraise land and commercial property. A model merges spellings of the same firm and drops banks, agencies and in-house teams. Each
                 firm's own website (robots.txt obeyed, honest user agent) is then read for what it says it appraises and its office phone.
  environmental  the city's Qualified Vendor list for OER Brownfield Incentive Grants (brsinc.com/nycbig, the program's administrator, 140 vendors with the work
                 each is approved for). Kept: vendors approved for site assessment, investigation, cleanup or hazardous material surveys.
  merge          adds both to data/professionals.json. The firms researched by hand on 2026-12-10 stay as they are and win on a name clash.

  cd lotwise/final/api && PYTHONPATH=.:../pipelines ../models/.venv/bin/python ../pipelines/professionals_expand.py appraisers environmental merge
  then ../pipelines/professionals.py loads the file into the database."""
import collections
import html
import json
import os
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import httpx

import broker_deals as B

APP = Path(__file__).resolve().parents[1]
CACHE = APP / "pipelines" / ".cache" / "pros"
DATA = APP / "data" / "professionals.json"
NYC = {"NEW YORK": "Manhattan", "KINGS": "Brooklyn", "QUEENS": "Queens", "BRONX": "Bronx", "RICHMOND": "Staten Island"}
ALL = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
ROLL = "https://data.ny.gov/Government-Finance/Currently-Licensed-Real-Estate-Appraisers/3nr4-s9yt"
client = anthropic.Anthropic(api_key=B.ENV["ANTHROPIC_API_KEY"])


def ask(prompt: str, schema: dict, model: str = "claude-sonnet-5-5", most: int = 16000) -> dict:
    for k in range(3):                                                        # an answer that is cut short or empty is asked for again with more room
        m = client.messages.create(model=model, max_tokens=most * 2 ** k, output_config={"format": {"type": "json_schema", "schema": schema}}, messages=[{"role": "user", "content": prompt}])
        text = next((b.text for b in m.content if b.type == "text"), "")
        try:
            return json.loads(text)
        except ValueError:
            print("  asked again:", m.stop_reason, flush=True)
    return {}


def obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


S, N, A = {"type": "string"}, {"type": ["string", "null"]}, lambda x: {"type": "array", "items": x}  # noqa: E731


def site_text(url: str) -> tuple[str, str]:
    """(final url, visible text) of a firm's home page plus one page about its services, or ('', '')."""
    try:
        if not B.allowed(url):
            return "", ""
        r = B.http.get(url, follow_redirects=True)
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            return "", ""
        home, text = str(r.url), B.page_text(r.text)[:6000]
        links = [urllib.parse.urljoin(home, h) for h, t in re.findall(r'href="([^"#]+)"[^>]*>(.*?)</a>', r.text, re.S)
                 if re.search(r"service|valuation|apprais|practice|what we do|expertise|land|about", h + html.unescape(re.sub("<[^>]+>", " ", t)), re.I)]
        links = [u for u in dict.fromkeys(links) if urllib.parse.urlparse(u).netloc == urllib.parse.urlparse(home).netloc and u.rstrip("/") != home.rstrip("/")]
        for u in links[:2]:
            time.sleep(3)
            if B.allowed(u):
                p = B.http.get(u, follow_redirects=True)
                if p.status_code == 200:
                    text += "\n\n" + B.page_text(p.text)[:5000]
        return home, text
    except (httpx.HTTPError, ValueError):
        return "", ""


# ---------------------------------------------------------------- appraisers
def find_site(name: str, office: str) -> str | None:
    """The website Google Places lists for a firm. Only a pointer: the site is then read and has to be that firm's, and the phone comes from the site itself."""
    try:
        r = httpx.post("https://places.googleapis.com/v1/places:searchText", timeout=30, json={"textQuery": f"{name} real estate appraisal {office}, New York", "pageSize": 1},
                       headers={"X-Goog-Api-Key": os.environ["PLACES_SERVER_KEY"], "X-Goog-FieldMask": "places.websiteUri"})
        return (r.json().get("places") or [{}])[0].get("websiteUri")
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def group_roll() -> list[dict]:
    """The roll's business names as firms that take outside clients. Saved, so the sites can be read again without asking the model to group them twice."""
    done, f = CACHE / "appraisers_grouped.json", CACHE / "dos_appraisers.json"
    if done.exists():
        return json.loads(done.read_text())
    if not f.exists():
        f.write_text(httpx.get("https://data.ny.gov/resource/3nr4-s9yt.json", params={"$limit": 50000}, timeout=120).text)
    by = collections.defaultdict(list)
    for r in json.loads(f.read_text()):
        if r.get("county") in NYC and r["license_type"].startswith("CERTIFIED GENERAL") and r.get("prin_bus_name"):
            by[r["prin_bus_name"].strip()].append(r)
    names = [{"name": k, "appraisers": len(v), "address": f"{v[0].get('prin_bus_addr1', '')}, {v[0].get('business_city', '')}"} for k, v in sorted(by.items())]
    firm = obj({"firm": S, "spellings": A(S), "kind": {"type": "string", "enum": ["appraisal_firm", "brokerage_valuation_group", "valuation_advisory", "bank_or_lender", "government_or_nonprofit",
                                                                                 "owner_or_developer_in_house", "one_person_under_own_name", "other"]}, "website": N})
    out = []
    for i in range(0, len(names), 90):
        out += ask("These are business names from New York State's roll of certified general real estate appraisers with an office in New York City, with how many appraisers list each one. "
                   "Group spellings of the same firm at the same company (CBRE, CBRE INC and CB RICHARD ELLIS are one firm) and give each firm: its usual public name in normal capitals, every spelling "
                   "from the list exactly as written, its kind, and its website's home page if you are confident of it (else null, never guess). kind: appraisal_firm = an independent firm whose business "
                   "is appraising property for outside clients. brokerage_valuation_group = the valuation arm of a brokerage. valuation_advisory = an accounting or advisory firm that values real estate "
                   "for outside clients. bank_or_lender, government_or_nonprofit and owner_or_developer_in_house do not take outside clients. one_person_under_own_name = the business name is just a "
                   "person's name.\n\n" + json.dumps(names[i:i + 90]), obj({"firms": A(firm)}))["firms"]
        print("  grouped", min(i + 90, len(names)), "of", len(names), flush=True)
    firms = {}
    for x in out:                                                             # the same firm can come back from two batches
        k = re.sub(r"[^a-z0-9]", "", x["firm"].lower())
        a = firms.setdefault(k, {**x, "spellings": []})
        a["spellings"] = sorted(set(a["spellings"]) | {s for s in x["spellings"] if s in by})
        a["website"] = a["website"] or x["website"]
    keep = []
    for x in firms.values():
        rows = [r for s in x["spellings"] for r in by[s]]
        if not rows or x["kind"] not in ("appraisal_firm", "brokerage_valuation_group", "valuation_advisory"):
            continue
        main = collections.Counter((r.get("prin_bus_addr1", "").title(), r["county"]) for r in rows).most_common(1)[0][0]
        keep.append({**x, "n": len(rows), "office": f"{main[0]}, {NYC[main[1]]}", "borough": NYC[main[1]]})
    keep.sort(key=lambda x: -x["n"])
    done.write_text(json.dumps(keep, indent=1))
    print("appraisers:", len(names), "names,", len(firms), "firms,", len(keep), "take outside clients", collections.Counter(x["kind"] for x in firms.values()).most_common(), flush=True)
    return keep


def step_appraisers():
    keep = group_roll()
    read = obj({"is_this_firm": {"type": "boolean"}, "specialties": A({"type": "string", "enum": ["development_site", "land", "air_rights", "ground_lease", "condemnation", "lender"]}),
                "office_phone": N, "says": N})

    def look(x, url):
        home, text = site_text(url) if url else ("", "")
        if not text:
            return home, {}
        return home, ask(f"Text from the website of what should be the appraisal firm \"{x['firm']}\" ({x['office']}).\n1 is_this_firm: is this that firm's own site? 2 specialties: only the kinds of work the text itself "
                "says the firm appraises or does: development_site (development sites, proposed construction, redevelopment), land (vacant land), air_rights (air or development rights, TDRs), ground_lease "
                "(ground leases, leased fee, leasehold), condemnation (eminent domain, litigation support, tax certiorari), lender (appraisals for banks and lenders). Leave out anything not stated. "
                "3 office_phone: the main office phone shown, as 212-555-0100, or null. 4 says: one plain sentence of at most 22 words, in your own words, on what the site says the firm appraises, "
                "or null.\n\n" + text[:11000], read, "claude-haiku-5-5", 1500)

    def one(x):
        home, d = look(x, x["website"])
        if not d.get("is_this_firm"):
            home, d = look(x, find_site(x["firm"], x["office"]))
        ok = d.get("is_this_firm")
        return {"kind": "appraiser", "firm": x["firm"], "website": home if ok else None, "phone": d.get("office_phone") if ok else None, "office": x["office"], "boroughs": ALL,
                "specialties": ["certified_general"] + (d.get("specialties") or [] if ok else []),
                "evidence": f"{x['n']} state certified general appraiser{'s' if x['n'] > 1 else ''} on New York's license roll." + (f" {d['says']}" if ok and d.get("says") else ""),
                "evidence_url": ROLL, "n": x["n"], "firm_kind": x["kind"]}
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, keep))
    (CACHE / "appraisers.json").write_text(json.dumps(res, indent=1))
    print("appraisers:", len(res), "firms,", sum(bool(r["website"]) for r in res), "with a confirmed website,", sum(len(r["specialties"]) > 1 for r in res), "with stated specialties")


# ---------------------------------------------------------------- environmental
WORK = [("phase_1", r"Phase I Environmental"), ("phase_2", r"Environmental Investigation|Remedial Investigation|Phase II|Soil Sampling|Environmental Drilling"),
        ("remediation", r"Environmental Remediation|Soil Remediation|Remediation Contractor|Engineering Controls|Environmental Contractor"),
        ("pre_demolition_survey", r"Asbestos/Lead|Hazardous Material")]
NOT_FOR_SELLERS = r"^(Attorney|Architect|Insurance Agent/Broker|Land Surveyor|Landscape Architect|Grant Writer|Non-Profit Service Provider|Planner|Lab Analysis|Title Insurance.*|Backfill|Trade Waste Broker|Other.*)$"
MAIL = r"gmail|yahoo|aol|hotmail|outlook|verizon|optonline|msn|icloud|comcast|earthlink"


def step_environmental():
    pages, out = json.loads((CACHE / "qv.json").read_text()), []
    for url, p in pages.items():
        t = p["text"]
        services = [s.strip() for s in t.split("Qualified Services:")[-1].split("|") if s.strip()] if "Qualified Services:" in t else []
        acts = [s.strip() for s in t.split("Qualified Activities:")[-1].split("Qualified Services:")[0].split("|") if s.strip()] if "Qualified Activities:" in t else []
        tags = [k for k, pat in WORK if re.search(pat, " | ".join(acts + services))] + ["oer_vendor"]
        core = [s for s in services if not re.match(NOT_FOR_SELLERS, s)]
        if not core or not set(tags) & {"phase_1", "phase_2", "remediation", "pre_demolition_survey"}:
            continue
        mail, phone = re.search(r"@([\w.-]+\.\w+)", t), re.search(r"\(?(\d{3})\)?[ .-]?(\d{3})[ .-]?(\d{4})", t)
        dom = mail[1].lower() if mail and not re.search(MAIL, mail[1], re.I) else None                       # the firm's domain only: no names or e-mail addresses are kept
        did = [a for a in acts if a not in ("Pre-Development", "Technical Assistance")][:4]
        out.append({"kind": "environmental", "firm": re.sub(r",? (Inc|LLC|Corp|Ltd|P\.?C|D\.?P\.?C|L\.?P|PLLC)\.?$", "", p["name"].strip(), flags=re.I).strip(" ,"), "website": f"https://{dom}" if dom else None,
                    "phone": f"{phone[1]}-{phone[2]}-{phone[3]}" if phone and phone[1] not in ("917", "347", "929", "646") else None, "office": None, "boroughs": ALL, "specialties": tags,
                    "evidence": "On the city's list of qualified vendors for OER cleanup grants" + (f", approved for {', '.join(did).lower()}" if did else "") + ".", "evidence_url": url})

    def live(x):                                                               # a domain that does not answer is not shown as a website
        try:
            r = B.http.get(x["website"], follow_redirects=True) if x["website"] and B.allowed(x["website"]) else None
            x["website"] = str(r.url).split("?")[0] if r is not None and r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            x["website"] = None
        return x
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(live, out))
    (CACHE / "environmental.json").write_text(json.dumps(out, indent=1))
    print("environmental:", len(pages), "vendors on the list,", len(out), "do site work a seller needs,", sum(bool(x["website"]) for x in out), "with a live website", collections.Counter(t for x in out for t in x["specialties"]).most_common())


# ---------------------------------------------------------------- merge
def key(name: str) -> str:
    return re.sub(r"\b(inc|llc|corp|ltd|pc|dpc|group|associates|the|and|of|new york|services|valuation advisory|environmental|engineering|consulting|consultants)\b|[^a-z0-9]", "", name.lower())


def step_merge(appraisers: int = 92, environmental: int = 89):
    d = json.loads(DATA.read_text())
    hand = [f for f in d["firms"] if not f.get("list")]
    have = {(f["kind"], key(f["firm"])) for f in hand}
    new = []
    for kind, most in (("appraiser", appraisers), ("environmental", environmental)):
        rows = json.loads((CACHE / f"{kind}s.json" if kind == "appraiser" else CACHE / "environmental.json").read_text())
        rows.sort(key=lambda r: (-len(r["specialties"]), -r.get("n", 0), not r["website"], r["firm"]))
        seen, got = set(), 0
        for r in rows:
            k = (kind, key(r["firm"]))
            if k in have or k in seen or got == most or any(k[1] and (k[1] in h[1] or h[1] in k[1]) for h in have if h[0] == kind):
                continue
            seen.add(k)
            got += 1
            new.append({k2: r[k2] for k2 in ("kind", "firm", "website", "phone", "office", "boroughs", "specialties", "evidence", "evidence_url")} | {"list": "nys_license_roll" if kind == "appraiser" else "nyc_big_vendors"})
    d["firms"] = hand + new
    d["about"] = d["about"].split(" Added 2026-12-16")[0] + (" Added 2026-12-16 (pipelines/professionals_expand.py): appraisal firms with state certified general appraisers in the five boroughs, from "
                                                            "New York State's license roll, each firm's stated work read from its own website. Environmental firms from the city's Qualified Vendor list for OER "
                                                            "Brownfield Incentive Grants. Numbers with the city's usual cell phone area codes are left out. New tags: certified_general, oer_vendor (on that city list).")
    DATA.write_text(json.dumps(d, indent=1))
    print("merge:", collections.Counter(f["kind"] for f in d["firms"]))


if __name__ == "__main__":
    steps = {"appraisers": step_appraisers, "environmental": step_environmental, "merge": step_merge}
    for a in sys.argv[1:]:
        steps[a]()
        sys.stdout.flush()
