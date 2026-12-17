"""Install the blended comp model (blend.py: 3.5 and 10.5 year copies, 50/50) for this January. First models/areas/ship.py puts in the shared parts (fundamentals, lot profiles, comp facts in the
database), then this adds the validation model and the jointly trained weights and adjustment, and sets the range on past yearly valuations."""
import importlib.util, json
from sklearn.linear_model import QuantileRegressor
import test as CT
import blend as BL
import chain as CH
from chain import *
spec = importlib.util.spec_from_file_location("areas_ship", Path(__file__).resolve().parents[1] / "areas" / "ship.py"); AS = importlib.util.module_from_spec(spec); spec.loader.exec_module(AS)
LOCK = CT.LOCK

def ranges(E):
    """half width (log) = a + b x spread of the comps + c x how much they differ + d x how much the two copies disagree, set to hold 2 in 3 sales"""
    d = F["day"]; ok = np.isfinite(E[:, 0]); X = E[:, 1:4]; f = lambda m: (lambda q: [float(q.intercept_), *map(float, q.coef_)])(QuantileRegressor(quantile=.667, alpha=0, solver="highs").fit(X[m], np.abs(E[m, 0]))); held = []
    for v in range(2018, NOW + 1): past, now = ok & (d < D(v, 1, 1)) & (F["known"] < D(v, 1, 1) - LEAD), ok & (d >= D(v, 1, 1)) & (d < D(v + 1, 1, 1)); b = f(past); held += list(np.abs(E[now, 0]) <= np.clip(b[0] + X[now] @ b[1:], .15, .9))
    print(f"range set on past years only holds {np.mean(held):.0%} of the sales of 2018 to {NOW}"); return f(ok)

def pack(m):
    """a CatBoost model as flat arrays: depth of each tree, then feature and border of every split, then leaf values (land._flat reads it)"""
    import base64, tempfile, os
    from array import array
    f = tempfile.mktemp(suffix=".json"); m.save_model(f, format="json"); J = json.load(open(f)); os.remove(f); T = J["oblivious_trees"]; b64 = lambda t, v: base64.b64encode(array(t, v).tobytes()).decode(); sp = [s for t in T for s in (t["splits"] or [])]; assert all(s["split_type"] == "FloatFeature" for s in sp)
    return {"depth": b64("B", [len(t["splits"] or []) for t in T]), "feature": b64("B", [s["float_feature_index"] for s in sp]), "border": b64("f", [s["border"] for s in sp]), "leaf": b64("d", [x for t in T for x in t["leaf_values"]]), "scale": J["scale_and_bias"][0], "bias": J["scale_and_bias"][1][0]}

def past(C, store):
    """model_store/years/<year>.json.gz: both copies of the model as they stood in January of every year from 2013 to this one, for valuations as of any date"""
    import gzip
    out = {}
    for v in range(2013, NOW + 1):
        out[v] = []
        for w, R, f, VQ, Ms in C: M, m, rr = Ms[v], VQ[v][3]["pair"], None; F.clear(); F.update(f); q = VQ[v][2]["pair"][rows(VQ[v][0])]; out[v].append({"window": w, "fund": "l_fund" if w == BL.WINDOWS[-1] else "l_fund_short", "scale": f["scale"], "mean": M["mu"].tolist(), "sd": M["sd"].tolist(), "weights": M["w"].tolist(), "share": (M["adj"][:, 0] / M["ds"][0]).tolist(), "gap_limits": [float(M["lo"][0]), float(M["hi"][0])], "noise": np.quantile(q, np.linspace(0, 1, 101)).tolist(), "site_trees": [pack(x) for x in (R["M"] if v == NOW else R["by_year"][v]).ms], "validation_trees": pack(m)})
    (store / "years").mkdir(exist_ok=True)
    for v, x in out.items():
        with gzip.open(store / "years" / f"{v}.json.gz", "wt") as g: json.dump(x, g)
    for f in [*store.glob("site_view*.py"), *store.glob("validation*.py")]: f.unlink()      # the same models as python code take 150 MB of memory, as arrays 10
    print("models by year", list(out))

def main():
    ys = list(range(2013, NOW + 1)); C = BL.copies(ys); E = BL.value(C, ys); long_ = C[-1][1]; AS.main(long_, int((long_["known"] < D(NOW, 1, 1) - LEAD).sum())); from lotwise import db, lot_profile as LP; store = LP.PCA_PATH.parent; ver = f"blend-{AS.date.today().isoformat()}"; F.clear(); F.update(C[0][2]); rng = ranges(E); ms, short = [], C[0][1]
    for w, R, f, VQ, Ms in C:
        F.clear(); F.update(f); T, _, q, m = VQ[NOW]; M = Ms[NOW]; main_ = w == BL.WINDOWS[-1]; tag = "" if main_ else "_short"; noise = np.quantile(q["pair"][rows(T)], np.linspace(0, 1, 101)).tolist()
        ms.append({"window": w, "learned_from": len(T), "site": f"site_view{tag}_", "validation": f"validation{tag}", "fund": f"l_fund{tag}", "scale": f["scale"], "mean": M["mu"].tolist(), "sd": M["sd"].tolist(), "weights": M["w"].tolist(), "share": (M["adj"][:, 0] / M["ds"][0]).tolist(), "gap_limits": [float(M["lo"][0]), float(M["hi"][0])], "noise": noise}); print(w, "years: learned from", len(T), "sales, share of the fundamentals gap adjusted", np.round(ms[-1]["share"], 2))
    J = json.loads((store / "land_model.json").read_text()); [J.pop(k, None) for k in ("areas", "chain", "scale")]; past(C, store); J.update(version=ver, year=NOW, range=rng, models=ms, least=4, most=8, worth=.1, equal=True, limit_km=CH.LIMIT, topics=CH.TOPICS, log=CH.LOGS, raw_facts=len(A["Zcols"]), inputs={k: CH.UNI[k] for k in ("site", "sale")}); (store / "land_model.json").write_text(json.dumps(J)); d, ar, e = F["day"], F["ar"], E[:, 0]; t = (d >= D(2016, 1, 1)) & (d < D(2025, 1, 1)) & np.isfinite(e); x = lambda k: round(float(g_(e[k])), 1)
    met = {"model": "50/50 blend of 3.5 and 10.5 year copies, raw lot facts, step 4 on evidence, fundamentals, date and distance, sales within 1.5 miles, equal weights", "test": "rolling, 2016 to 2024, each year by models that only knew earlier sales", "test_sales": int(t.sum()), "handover": "each January's model is phased in over the year", "data_from": K.FROM, "test_miss_pct": x(t), "test_miss_manhattan_pct": x(t & (ar == 0)), "test_miss_brooklyn_pct": x(t & (ar == 1)), "test_miss_other_pct": x(t & (ar == 2)), "random_nearby_miss_pct": 44.7}; print(met); np.save(K.CACHE / "err" / "blend.npy", E)
    with db.conn() as cx, cx.cursor() as cur:
        cols = ["l_own", "own_years", "homes"] + [m["fund"] for m in ms if m["fund"] != "l_fund"]
        for c in cols: cur.execute(f"ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS {c} real")
        cur.execute(f"CREATE TEMP TABLE own (id text, {', '.join(f'c{k} real' for k in range(len(cols)))}) ON COMMIT DROP"); fl = lambda v: float(v) if np.isfinite(v) else None; V = [F["own"], F["own_years"], A["units"]] + [c[1]["h"] for c, m in zip(C, ms) if m["fund"] != "l_fund"]
        with cur.copy("COPY own FROM STDIN") as cp:
            for k in range(len(A["id"])): cp.write_row((str(A["id"][k]), *[fl(v[k]) for v in V]))
        cur.execute(f"UPDATE dev_site_sales d SET {', '.join(f'{c} = o.c{k}' for k, c in enumerate(cols))} FROM own o WHERE o.id = d.sale_id")
    with db.conn() as cx, cx.cursor() as cur:                                   # what step 2 knows about a past sale besides its price and the gaps, in the order of universe.json
        cur.execute("ALTER TABLE dev_site_sales ADD COLUMN IF NOT EXISTS l_site real[]"); cur.execute("CREATE TEMP TABLE sitef (id text, x real[]) ON COMMIT DROP"); Z = CH.SALE["x"][:, [k - 45 for k in CH.UNI["sale"] if k >= 45]]
        with cur.copy("COPY sitef FROM STDIN") as cp:
            for k in range(len(A["id"])): cp.write_row((str(A["id"][k]), [float(x) for x in Z[k]]))
        cur.execute("UPDATE dev_site_sales d SET l_site = s.x FROM sitef s WHERE s.id = d.sale_id")
    db.run("UPDATE model_registry SET version = %s, kind = 'learned_blend', metrics = %s, notes = 'models/chain/ship.py', updated_at = now() WHERE name = 'land_value' RETURNING name", (ver, db.J(met)))
    n = int((C[0][2]["day"] < D(2025, 1, 1)).sum()); S = np.arange(n - 400, n, 4); S = S[C[0][2]["n"][S] >= 4]; P, H = [], []                  # what the live engine must reproduce: past sites on today's models
    for _, R, f, VQ, Ms in C:
        hs = R["M"].predict(R["X"][S]); h2 = R["h"][R["i"]].copy(); h2[S] = hs; F.clear(); F.update(f); F.update(flat(R["Q"], R["i"], R["h"], h2)); rr = rows(S); p = np.full(len(F["s"]), np.nan); p[rr] = VQ[NOW][3]["pair"].predict(seen(rr, True)); P.append({a: BL.scores_(a, {"pair": p}, Ms[NOW]) for a in S}); H.append(hs)
    pickle.dump({"ids": [str(A["id"][a]) for a in short["i"][S]], "comps": [BL.one(a, [p[a] for p in P])[0] for a in S], "site": np.mean(H, 0).tolist()}, open(K.CACHE / "err" / "parity.pkl", "wb"))
if __name__ == "__main__": main()
