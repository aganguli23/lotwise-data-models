"""Pull the facts the error study needs (2026-12-14): building facts and prices of every DOF sale 2016+, yearly assessments of our sale lots,
10 year Treasury. Cached in pipelines/.cache/err. Run from api/ like the other eval scripts."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines"))
import universe_v2 as U
from lotwise import db
O = U.CACHE / "err"; h = httpx.Client(timeout=180, headers=dict(U.http.headers), limits=httpx.Limits(max_connections=12))

def get(ds, p):
    for t in range(6):
        try:
            r = h.get(f"{U.NYC}/{ds}.json", params=p)
            if r.status_code == 200: return r.json()
            e = r.text[:200]
        except Exception as x: e = str(x)
        time.sleep(2 * (t + 1))
    raise SystemExit(f"{ds}: {e}")

def par(f, xs, n=10):
    with ThreadPoolExecutor(n) as p: return [r for part in p.map(f, xs) for r in part]

def save(name, rows): json.dump(rows, open(O / f"{name}.json", "w")); print(name, len(rows), flush=True)

if __name__ == "__main__":
    S = "sale_date,sale_price,gross_square_feet,land_square_feet,building_class_at_time_of,year_built,residential_units,total_units"
    months = [f"{y}-{m:02d}" for y in range(2016, 2026) for m in range(1, 13)]
    nxt = lambda m: f"{int(m[:4]) + (m[5:] == '12')}-{int(m[5:]) % 12 + 1:02d}"
    save("sales", par(lambda m: get("w2pb-icbu", {"$select": "bbl,latitude,longitude," + S, "$where": f"sale_price>10000 AND sale_date>='{m}-01' AND sale_date<'{nxt(m)}-01'", "$limit": 50000}), months)
         + [{**r, "bbl": f"{r['borough']}{int(r['block']):05d}{int(r['lot']):04d}"} for r in get("usep-8jbt", {"$select": "borough,block,lot," + S, "$where": "sale_price>10000 AND sale_date>='2026-01-01'", "$limit": 100000})])
    db.pool.open(); b = [r["b"] for r in db.all("SELECT DISTINCT primary_bbl b FROM dev_site_sales WHERE usable_for_model AND primary_bbl IS NOT NULL")]; ch = [b[i:i + 120] for i in range(0, len(b), 120)]
    q = lambda c: ",".join(f"'{x}'" for x in c)
    save("roll_new", par(lambda c: get("8y4t-faws", {"$select": "parid,year,period,curmkttot,curmktland,gross_sqft,bldg_class,yrbuilt,units,num_bldgs,extracrdt,owner", "$where": f"parid in({q(c)})", "$limit": 50000}), ch))
    save("roll_old", par(lambda c: get("yjxr-fw8i", {"$select": "bble,year,fullval,avland,avtot,bldgcl,stories,ltfront,bldfront,blddepth", "$where": f"bble in({q(c)})", "$limit": 50000}), ch))
    (O / "dgs10.csv").write_text(httpx.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd=2009-01-01", timeout=60).text); print("rates ok")
