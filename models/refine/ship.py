"""Train the locked design on all sales from 2011 to 2024 and install it (2026-12-14). Sales after 2024 teach the model nothing (their permits
have not had 2 years to show up) but they are comps for today's valuations. The published test is of the same design trained to 2020
(final.py, which must run first: it also sets the range).
Writes: model_store/{land_model.json, site_view_*.py, lot_pca.json}; tables building_sales and dev_site_sales (old rows stay for past
valuations but are no longer comps)."""
import json, sys
from collections import Counter, defaultdict
from datetime import date, timedelta
import numpy as np
import pickle
import core as K, grid as G, lab3 as L3, stage2 as S2
from core import A, LEAD, PAIR
from lotwise import db, lot_profile as LP
sys.path.insert(0, str(K.CACHE.parent))

def main():
    K.load(2010); db.pool = type(db.pool)(db.pool.conninfo, open=True, kwargs=db.pool.kwargs); spots = [[float(r["lat"]), float(r["lon"]), float(r["latest_count"] or 0)] for r in db.all("SELECT lat, lon, latest_count FROM ped_counts")]
    P = np.array(spots); A["lped"] = np.log(P[((A["lat"][:, None] - P[:, 0]) ** 2 + ((A["lon"][:, None] - P[:, 1]) * .758) ** 2).argmin(1), 2] + 100)
    K.POOL.update(cap=L3.DES["cap"]); des = L3.DES
    # fundamentals score of every sale to date, each from a model that only saw sales known 90 days before that year began (and none after 2024)
    W = K.queries(end=10 ** 9); wd = np.array([q["t"] + LEAD for q in W]); wk = np.array([max(q["t"] + LEAD, A["permit"][q["i"]]) for q in W]); wt = S2.trend_table([q["t"] for q in W]); WX = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], wt) for q in W], float); wy = np.array([q["a"] for q in W]); h = np.full(len(A["y"]), np.nan)
    cu = [K.D(v, 1, 1) for v in range(2012, 2026)]
    for lo, hi in zip(cu, cu[1:] + [10 ** 9]): now, t = (wd >= lo) & (wd < hi), (wk < lo - LEAD) & (wd < K.END); h[[W[a]["i"] for a in np.nonzero(now)[0]]] = S2.Direct().fit(WX[t], wy[t]).predict(WX[now])
    Q = [q for q in W if q["t"] + LEAD < K.END]; y = np.array([q["a"] for q in Q]); day = np.array([q["t"] + LEAD for q in Q])
    S = G.prep(Q, h, des["cap"], des["lam"], des["lim"]); mu, sd, b = G.fit([S[a] for a in np.nonzero(day >= K.D(2012, 1, 1))[0]], des["l2"]); TR = S2.trend_table([q["t"] for q in Q])
    X = np.array([S2.direct_x(q["i"], q["t"], K.LV[q["t"]], TR) for q in Q], float); d = S2.Direct().fit(X, y); store = LP.PCA_PATH.parent; rng = json.load(open(K.CACHE / "err" / "locked.json"))["range"]
    for k, m in enumerate(d.ms): m.save_model(str(store / f"site_view_{k}.py"), format="python")
    one = Counter(); tot = Counter()
    for r in db.all("SELECT left(bldgclass_at_sale, 2) c, tax_class_at_sale t FROM dev_sites WHERE coalesce(tax_class_at_sale, '') <> ''"): tot[r["c"]] += 1; one[r["c"]] += str(r["t"]).startswith("1")
    # how city values moved, borough by borough: the same commercial lots followed from one lot file to the next
    import universe_cre as UC, multiprocessing as mp
    UC.WANT = {str(x) for x in A["bbl"]}
    with mp.get_context("fork").Pool(6) as pool: plu = dict(pool.imap_unordered(UC.release, [v for v, _ in UC.REL[6:]]))
    idx = {}
    for dg, name in zip("12345", ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")):
        s, prev, seq = 0., None, []
        for v, dt in UC.REL[6:]:
            cur = {b_: (UC.num(r.get("assesstot")) or 0, r.get("bldgclass"), UC.num(r.get("bldgarea"))) for b_, r in plu[v].items() if b_[0] == dg}
            if prev: g = [np.log(c[0] / prev[b_][0]) for b_, c in cur.items() if b_ in prev and c[0] > 0 and prev[b_][0] > 0 and c[1:] == prev[b_][1:]]; s += float(np.median(g)) if len(g) > 30 else 0.
            seq.append([dt, round(s, 4)]); prev = cur
        idx[name] = seq
    json.dump({"version": f"comp-grid-{date.today().isoformat()}", "trained_on": len(Q), "comps": {"least": des["k"]["lo"], "most": des["k"]["hi"], "worth": des["k"]["tau"], "max_km": des["cap"], "share": des["lam"], "limit": des["lim"], "factors": G.GAPS, "logic": G.B0.tolist(), "mean": mu.tolist(), "sd": sd.tolist(), "beta": b.tolist()}, "site_models": len(d.ms), "site_inputs": S2.DIRECT, "components": 28, "range": rng,
               "class_one": sorted(c for c in tot if tot[c] >= 5 and one[c] / tot[c] > .5), "building_classes": sorted({str(x) for v in A["bs"].values() for x in np.unique(v[4])}), "assess_index": idx, "foot_spots": spots}, open(store / "land_model.json", "w"))
    json.dump({"version": f"refined-{date.today().isoformat()}", "columns": A["Zcols"], "mean": A["zmu"].tolist(), "std": A["zsd"].tolist(), "components": A["vt"][:28].tolist(), "clip": 10, "k": 28, "log_columns": A["logs"]}, open(store / "lot_pca.json", "w"))
    print("comp weights (per standard deviation of gap, + = counts against a comp):", {n: f"{x * G.T:.2f} (logic {l})" for n, x, l in zip(G.GAPS, b, G.B0)}); print("assessments, log change since", UC.REL[6][1], {k: v[-1][1] for k, v in idx.items()})
    z = {k: v for k, v in np.load(K.CACHE / "err" / "buildings.npz").items()}; ps = z["price"] / np.maximum(z["gsf"], 1); good = (z["gsf"] > 300) & (ps > 30) & (ps < 5000)
    with db.conn() as cx, cx.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS building_sales"); cur.execute("CREATE TABLE building_sales (bbl text, boro char(1), d date, price bigint, lpsf real, cls text, lat real, lon real)")
        with cur.copy("COPY building_sales FROM STDIN") as cp:
            for i in range(len(z["bbl"])): cp.write_row((str(z["bbl"][i]), str(z["bbl"][i])[0], K.D0 + timedelta(int(z["day"][i])), int(z["price"][i]), float(np.log(ps[i])) if good[i] else None, str(z["cls"][i]), float(z["lat"][i]), float(z["lon"][i])))
        cur.execute("CREATE INDEX ON building_sales (bbl)"); cur.execute("CREATE INDEX ON building_sales (boro, cls, d)")
        for c in ("l_asis real", "l_city real", "l_fund real", "built_ratio real"): cur.execute(f"ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS {c}")
        cur.execute("UPDATE dev_site_sales SET usable_for_model = false, exclude_reason = coalesce(exclude_reason, 'before_2026_12_refinement')")
        keep = [r["column_name"] if isinstance(r, dict) else r[0] for r in cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'dev_site_sales' AND column_name NOT IN ('l_asis','l_city','l_fund','built_ratio','cluster')").fetchall()]
        cur.execute(f"""INSERT INTO dev_site_sales ({','.join(keep)}) SELECT {','.join(keep)} FROM dev_sites WHERE sale_year >= 2013 AND usable_for_model AND NOT ppbsf_outlier
                        ON CONFLICT (sale_id) DO UPDATE SET {','.join(f'{c} = EXCLUDED.{c}' for c in keep if c != 'sale_id')}""")
        cur.executemany("UPDATE dev_site_sales SET l_asis = %s, l_city = %s, l_fund = %s, built_ratio = %s WHERE sale_id = %s", [(None if not np.isfinite(a) else float(a), None if not np.isfinite(v) else float(v), None if not np.isfinite(h_) else float(h_), float(r), str(i)) for a, v, h_, r, i in zip(A["asis"], A["lav"], h, A["ratio"], A["id"])])
    db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at) VALUES ('land_value', %s, 'comp_grid', true, %s, 'models/refine/ship.py', now()) ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = EXCLUDED.kind,
              active = true, metrics = EXCLUDED.metrics, notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (f"comp-grid-{date.today().isoformat()}", db.J({"trained_on": len(Q), "design": {k: v for k, v in des.items()}, "lead_days": LEAD, **json.load(open(K.CACHE / "err" / "locked.json")).get("test", {})})))
    db.run("UPDATE model_registry SET active = false, notes = 'replaced by land_value (models/refine)' WHERE name = 'comp_ranker' RETURNING name")
    n = len(Q); ds = d.predict(X[-400:]); out = []                             # what the live engine must reproduce: the site scored by today's model
    for q, hs in zip(Q[-400:], ds): z1 = h.copy(); z1[q["i"]] = hs; out.append(G.value(G.prep([q], z1, des["cap"], des["lam"], des["lim"])[0], (mu, sd, b), **des["k"]))
    pickle.dump({"ids": [str(A["id"][q["i"]]) for q in Q[-400:]], "comps": out, "site": ds}, open(K.CACHE / "err" / "parity.pkl", "wb"))
    print(db.one("SELECT count(*) n, min(sale_date) FROM dev_site_sales WHERE usable_for_model"), db.one("SELECT count(*) n, pg_size_pretty(pg_total_relation_size('building_sales')) size FROM building_sales"))

if __name__ == "__main__": main()
