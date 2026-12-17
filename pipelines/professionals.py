"""Load the researched appraisal and environmental firms (data/professionals.json) and NYC's OER cleanup projects
(NYC Open Data 3279-pp7v) into final's database. Run from lotwise/final/api:
  PYTHONPATH=. ../models/.venv/bin/python ../pipelines/professionals.py"""
import json
import sys
from pathlib import Path

import httpx

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "api"))
from lotwise import db  # noqa: E402
from lotwise.config import SOCRATA_APP_TOKEN  # noqa: E402

db.pool.open()
firms = json.load(open(APP / "data" / "professionals.json"))["firms"]
db.run("DELETE FROM professionals")
for f in firms:
    db.run("""INSERT INTO professionals (kind, firm, website, phone, office, boroughs, specialties, evidence, evidence_url)
              VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
           (f["kind"], f["firm"], f["website"], f["phone"], f["office"], f["boroughs"], f["specialties"], f["evidence"], f["evidence_url"]))
print("professionals:", db.one("SELECT count(*) n FROM professionals")["n"])

rows = httpx.get("https://data.cityofnewyork.us/resource/3279-pp7v.json", params={"$limit": 50000},
                 headers={"X-App-Token": SOCRATA_APP_TOKEN}, timeout=120).raise_for_status().json()
db.run("DELETE FROM oer_sites")
for r in rows:
    if not r.get("latitude"):
        continue
    db.run("""INSERT INTO oer_sites VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (oer_numbers) DO NOTHING""",
           (r.get("oer_project_numbers"), r.get("project_name"), r.get("bbl"), r.get("borough"), r.get("oer_program"), r.get("phase"),
            r.get("class"), (r.get("project_specific_document") or {}).get("url"), float(r["latitude"]), float(r["longitude"])))
print("oer_sites:", db.one("SELECT count(*) n FROM oer_sites")["n"])
