"""Yearly retrain, last step: learn this January's recipe for each area (recipe.py) and install it.
Writes model_store/{land_model.json, site_view_*.py, lot_pca.json}, tables building_sales and dev_site_sales, and the model registry."""
import json, pickle, sys
import multiprocessing as mp
from collections import Counter
from datetime import date, timedelta
import numpy as np
from recipe import *
from lotwise import db, lot_profile as LP
sys.path.insert(0, str(K.CACHE.parent))

def assess_index():
    """how city values moved, borough by borough: the same commercial lots followed from one lot file to the next"""
    import universe_cre as UC
    UC.WANT = {str(x) for x in A["bbl"]}; idx = {}; REL = [r for r in UC.REL if r[1] >= "2012-06"]
    with mp.get_context("fork").Pool(6) as p: plu = dict(p.imap_unordered(UC.release, [v for v, _ in REL]))
    for dg, name in zip("12345", ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")):
        s, prev, seq = 0., None, []
        for v, dt in REL:
            cur = {b: (UC.num(r.get("assesstot")) or 0, r.get("bldgclass"), UC.num(r.get("bldgarea"))) for b, r in plu[v].items() if b[0] == dg}
            if prev: g = [np.log(c[0] / prev[b][0]) for b, c in cur.items() if b in prev and c[0] > 0 and prev[b][0] > 0 and c[1:] == prev[b][1:]]; s += float(np.median(g)) if len(g) > 30 else 0.
            seq.append([dt, round(s, 4)]); prev = cur
        idx[name] = seq
    return idx

def main(R=None, nl=0):
    """R: sites, scores and fundamentals model from the learned comp model (models/chain/ship.py). Without it the rule based recipe is installed"""
    rule = R is None; R = R or prepare(); h, ver, areas, rng, M = R["h"], f"area-grid-{date.today().isoformat()}", {}, None, []
    if rule: G = R["G"]; nl = int(learn(NOW, R["day"], R["known"]).sum()); M = [weights(NOW, r, R["c"][r]) for r in range(3)]; rng = ranges(R)
    for r, (mu, sd, b) in enumerate(M):
        kd, lam, cap, win, j = CONF[R["c"][r]]; areas[AREAS[r]] = {"weights_from": kd, "max_km": cap, "years": win, "least": KS[j][0], "most": KS[j][1], "worth": KS[j][2], "share": lam, "limit": LIM, "odd": ODD, "flat": FLAT, "factors": [GAPS[g] for g in G], "logic": (LOGIC[G] / .6).tolist(), "mean": mu.tolist(), "sd": sd.tolist(), "beta": np.asarray(b).tolist()}
        print(AREAS[r], "|", say(CONF[R["c"][r]]), "|", {GAPS[g]: round(float(x * .6), 2) for g, x in zip(G, b)})
    db.pool = type(db.pool)(db.pool.conninfo, open=True, kwargs=db.pool.kwargs); store = LP.PCA_PATH.parent; one, tot = Counter(), Counter()
    for k, m in enumerate(R["M"].ms): m.save_model(str(store / f"site_view_{k}.py"), format="python")
    for r in db.all("SELECT left(bldgclass_at_sale, 2) c, tax_class_at_sale t FROM dev_sites" + K.TAG + " WHERE coalesce(tax_class_at_sale, '') <> ''"): tot[r["c"]] += 1; one[r["c"]] += str(r["t"]).startswith("1")
    pg = float(np.median(np.concatenate([q["X"][:, P["profile_gap"]] for q in R["Q"][-300:]])))
    json.dump({"version": ver, "trained_on": nl, "areas": areas, "site_models": len(R["M"].ms), "site_inputs": S2.DIRECT, "components": 28, "profile_gap": pg, "range": rng, "class_one": sorted(c for c in tot if tot[c] >= 5 and one[c] / tot[c] > .5),
               "building_classes": sorted({str(x) for v in A["bs"].values() for x in np.unique(v[4])}), "assess_index": assess_index(), "foot_spots": A["spots"].tolist()}, open(store / "land_model.json", "w"))
    json.dump({"version": ver, "columns": A["Zcols"], "mean": A["zmu"].tolist(), "std": A["zsd"].tolist(), "components": A["vt"][:40].tolist(), "clip": 10, "k": 40, "log_columns": A["logs"]}, open(store / "lot_pca.json", "w"))
    z = {k: v for k, v in np.load(K.CACHE / "err" / f"buildings{K.TAG}.npz").items()}; ps = z["price"] / np.maximum(z["gsf"], 1); good = (z["gsf"] > 300) & (ps > 30) & (ps < 5000); fl = lambda v: float(v) if np.isfinite(v) else None
    with db.conn() as cx, cx.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS building_sales"); cur.execute("CREATE TABLE building_sales (bbl text, boro char(1), d date, price bigint, lpsf real, cls text, lat real, lon real)")
        with cur.copy("COPY building_sales FROM STDIN") as cp:
            for i in range(len(z["bbl"])): cp.write_row((str(z["bbl"][i]), str(z["bbl"][i])[0], K.D0 + timedelta(int(z["day"][i])), int(z["price"][i]), float(np.log(ps[i])) if good[i] else None, str(z["cls"][i]), float(z["lat"][i]), float(z["lon"][i])))
        cur.execute("CREATE INDEX building_sales_bbl ON building_sales (bbl)"); cur.execute("CREATE INDEX building_sales_near ON building_sales (boro, cls, d)"); mine = ("l_asis", "l_city", "l_fund", "l_pcs", "built_ratio", "l_own", "own_years", "homes", "l_fund_short", "l_site")
        for c in ("l_asis real", "l_city real", "l_fund real", "l_pcs real[]", "built_ratio real"): cur.execute(f"ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS {c}")
        cur.execute("UPDATE dev_site_sales SET usable_for_model = false, exclude_reason = coalesce(exclude_reason, 'not_in_current_universe')")
        keep = [r["column_name"] if isinstance(r, dict) else r[0] for r in cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'dev_site_sales' AND column_name <> 'cluster' AND NOT column_name = ANY(%s)", (list(mine),)).fetchall()]
        cur.execute(f"""INSERT INTO dev_site_sales ({','.join(keep)}) SELECT {','.join(keep)} FROM dev_sites{K.TAG} WHERE sale_year >= 2008 AND usable_for_model AND NOT ppbsf_outlier
                        ON CONFLICT (sale_id) DO UPDATE SET {','.join(f'{c} = EXCLUDED.{c}' for c in keep if c != 'sale_id')}""")
        cur.execute("CREATE TEMP TABLE facts (id text, a real, v real, h real, p real[], r real) ON COMMIT DROP")
        with cur.copy("COPY facts FROM STDIN") as cp:
            for i in range(len(A["id"])): cp.write_row((str(A["id"][i]), fl(A["asis"][i]), fl(A["lav"][i]), fl(h[i]), [round(float(x), 5) for x in A["pc"][i]], float(A["ratio"][i])))
        cur.execute("UPDATE dev_site_sales d SET l_asis = f.a, l_city = f.v, l_fund = f.h, l_pcs = f.p, built_ratio = f.r FROM facts f WHERE f.id = d.sale_id")
    if not rule: return R
    test = json.loads((K.CACHE / "err" / "areas_test.json").read_text())
    db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, notes, updated_at) VALUES ('land_value', %s, 'area_grid', true, %s, 'models/areas/ship.py', now()) ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = EXCLUDED.kind,
              active = true, metrics = EXCLUDED.metrics, notes = EXCLUDED.notes, updated_at = now() RETURNING name""", (ver, db.J({"trained_on": nl, "lead_days": LEAD, "areas": {k: say(CONF[R["c"][r]]) for r, k in enumerate(AREAS)}, **test})))
    S = range(R["n"] - 400, R["n"], 4); hs, out = R["M"].predict(R["X"][list(S)]), []                  # what the live engine must reproduce: the site scored by today's model
    for a, x in zip(S, hs): s = R["i"][a]; was = h[s]; h[s] = x; out.append(price(a, NOW, R["c"][R["ar"][a]], M[R["ar"][a]])[0]); h[s] = was
    pickle.dump({"ids": [str(A["id"][R["i"][a]]) for a in S], "comps": out, "site": hs}, open(K.CACHE / "err" / "parity.pkl", "wb")); print(ver, "learned from", nl, "sales", db.one("SELECT count(*) n FROM dev_site_sales WHERE usable_for_model")); return R

if __name__ == "__main__": main()
