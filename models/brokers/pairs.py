"""Which broker for this site? A regression on pairs of deals (2026-12-16, the user asked for a trained model on more data). Every announced deal is joined to the city's facts about its lot by address, then compared
with every deal announced before it. One row per pair: how far apart the two sites are, in miles, price, size, density, time, zoning, borough and neighborhood. y is 1 when the same firm sold both. A logistic
regression learns what makes that likely, and a firm is ranked by its single most comparable past deal under those weights. How many deals a firm has is never an input (the user's earlier decision), and each firm's
pairs weigh the same in total up to a cap, so a busy firm cannot set the weights.

Rule written before the results: walk-forward, refitted every year on earlier deals. The version with the most real brokers in the first three wins. Within one sale of each other, the one with fewer inputs wins.

  cd lotwise/final/api && PYTHONPATH=. ../models/.venv/bin/python ../models/brokers/pairs.py [ship]"""
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from lotwise import db, property_lookup as PL

CACHE = Path(__file__).resolve().parents[2] / "pipelines" / ".cache" / "brokers" / "lots.json"
NAMES = ("miles apart", "price gap", "years between", "other borough", "other neighborhood", "size gap", "density gap", "other zoning type")
SETS = {"4 facts, learned": (0, 1, 2, 3), "6 facts, learned": (0, 1, 2, 3, 4, 5), "8 facts, learned": tuple(range(8))}


def lot_facts(rows):
    """Buildable size, density and zoning type of each deal's lot, from the city's lot file by lot number."""
    have = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    want = sorted({r["bbl"] for r in rows if r["bbl"]} - set(have))
    if want:
        PL.warm_lots(want)
    for b in want:
        try:
            s = PL.resolve_subject(None, bbl=b); have[b] = {"bsf": float(s.get("bsf") or 0), "far": float(s.get("max_far") or 0), "zone": str(s.get("zonedist1") or "")[:1]}
        except Exception as e:  # noqa: BLE001
            have[b] = {"bsf": 0, "far": 0, "zone": "", "why": str(e)[:60]}
    CACHE.write_text(json.dumps(have)); return have


def load(sites_only=True):
    R = db.all("""SELECT id, bbl, broker_firm f, sale_price::float8 p, buildable_sf::float8 b, announced d, lat, lon, borough, nta_code n, origin, usable, coalesce((raw->>'firm_closed')::bool, false) closed FROM broker_deals
                  WHERE announced IS NOT NULL AND lat IS NOT NULL AND sale_price > 0 AND broker_firm IS NOT NULL AND NOT raw ? 'duplicate_of' ORDER BY announced, id""")
    R = [r for r in R if r["usable"] or not sites_only]; L = lot_facts(R)
    for r in R:
        s = L.get(r["bbl"] or "", {}); r["size"] = math.log(r["b"] or s.get("bsf") or 0) if (r["b"] or s.get("bsf")) else np.nan; r["far"] = math.log(s["far"]) if s.get("far") else np.nan; r["zone"] = s.get("zone") or ""
    return R


def gaps(a, b, years):
    """how far apart two sites are, one number per fact, never negative. Unknown facts count as a middling gap."""
    g = lambda x, y, mid: mid if not (np.isfinite(x) and np.isfinite(y)) else min(abs(x - y), 3.)  # noqa: E731
    km = math.hypot((a["lat"] - b["lat"]) * 111.2, (a["lon"] - b["lon"]) * 84.3)
    return [math.log1p(km / 1.609), min(abs(math.log(a["p"] / b["p"])), 3.), math.log1p(max(years, 0)), float(a["borough"] != b["borough"]), float(not a["n"] or a["n"] != b["n"]), g(a["size"], b["size"], 1.), g(a["far"], b["far"], .5), float(not a["zone"] or not b["zone"] or a["zone"] != b["zone"])]


def fit(X, y, w, ridge=2.):
    """logistic regression: a bigger gap can only lower the odds"""
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; w = w / w.mean()

    def f(b):
        u = b[0] + Z @ b[1:]; p = 1 / (1 + np.exp(-u)); e = w * (p - y)
        return float((w * (np.logaddexp(0, u) - y * u)).sum() + ridge * b[1:] @ b[1:] / 2), np.r_[e.sum(), Z.T @ e + ridge * b[1:]]
    b = minimize(f, np.r_[-2., np.zeros(Z.shape[1])], jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(None, 0)] * Z.shape[1]).x
    return b[1:] / sd, b[0] - float((b[1:] / sd) @ mu)


def build(R):
    n = len(R); day = np.array([r["d"].toordinal() for r in R]); G = np.full((n, n, 8), np.nan)
    for i in range(n):
        for j in range(i):
            if day[j] < day[i] - 7: G[i, j] = gaps(R[i], R[j], (day[i] - day[j]) / 365.25)
    return G


def ranker(R, G, cols, first=2017, hist=None, train_rows=None):
    """walk forward: position of the real firm for every site sale since `first`"""
    F = np.array([r["f"] for r in R]); yr = np.array([r["d"].year for r in R]); shut = np.array([r["closed"] for r in R]); use = np.array([r["usable"] for r in R]); out = {}; M = {}
    for y in range(first, 2028 if train_rows is None else 2028):
        I, J = np.nonzero(np.isfinite(G[..., 0]) & (yr[:, None] < y) & (yr[None, :] < y))
        same = (F[I] == F[J]).astype(float); c = {f: (F[I] == f).sum() for f in set(F[I])}; w = np.array([min(1., 400 / c[f]) for f in F[I]])
        if same.sum() >= 15: M[y] = fit(G[I, J][:, cols], same, w) + (len(I),)
        if y == 2027: break
        for i in np.nonzero((yr == y) & use & ~shut)[0]:
            past = np.nonzero(np.isfinite(G[i, :, 0]) & ~shut & (use if hist is None else hist))[0]
            if len([j for j in past if use[j]]) < 25: continue
            s = G[i, past][:, cols] @ M[y][0]; best = {}
            for j, v in zip(past, s): best[F[j]] = max(best.get(F[j], -1e9), v)
            o = sorted(best, key=lambda f: -best[f]); out[R[i]["id"]] = (o.index(F[i]) + 1 if F[i] in o else 99, o[:3])
    return out, M


def rule(R, G):
    """the hand weighted points the app uses today, on the same sales"""
    F = np.array([r["f"] for r in R]); shut = np.array([r["closed"] for r in R]); use = np.array([r["usable"] for r in R]); out = {}
    for i, r in enumerate(R):
        past = np.nonzero(np.isfinite(G[i, :, 0]) & ~shut & use)[0]
        if r["d"].year < 2017 or shut[i] or not use[i] or len(past) < 25: continue
        g = G[i, past]; s = -np.minimum(np.expm1(g[:, 0]) * 1.609, 25) / 2.5 - .6 * g[:, 1] - .4 * np.expm1(g[:, 2]) + .6 * (1 - g[:, 3]); best = {}
        for j, v in zip(past, s): best[F[j]] = max(best.get(F[j], -1e9), v)
        o = sorted(best, key=lambda f: -best[f]); out[r["id"]] = (o.index(F[i]) + 1 if F[i] in o else 99, o[:3])
    return out


def main():
    db.pool.open(); S, A = load(), load(False); GS, GA = build(S), build(A); print(len(S), "site deals,", len(A), "with ordinary building sales,", sum(np.isfinite(r["size"]) for r in S), "site deals with a buildable size"); res = {"hand weighted rule": rule(S, GS)}; W = {}
    for n, c in SETS.items():
        res[n], W[n] = ranker(S, GS, list(c)); res[n + " + building sales"], W[n + " + building sales"] = ranker(A, GA, list(c), hist=np.array([r["usable"] for r in A]))
    ids = sorted(set.intersection(*[set(v) for v in res.values()])); rng = np.random.default_rng(0); base = np.array([res["hand weighted rule"][i][0] for i in ids]); print(len(ids), "sales since 2017, real broker had an earlier deal in", f"{np.mean(base < 99):.0%}")
    for n, v in res.items():
        r = np.array([v[i][0] for i in ids]); d = (r <= 3) * 1. - (base <= 3); b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1); p = min(1, 2 * min((b <= 0).mean(), (b >= 0).mean())); shown = [f for i in ids for f in v[i][1]]
        print(f"  {n:36s} first {np.mean(r == 1):.1%} top 3 {np.mean(r <= 3):.1%} top 10 {np.mean(r <= 10):.1%} 1/rank {np.mean(1 / r):.3f} p {p:.3f} firms shown {len(set(shown))} most shown {max(map(shown.count, set(shown))) / len(ids):.0%}")
    for n, m in W.items(): print(n, "pairs", m[2027][2], dict(zip([NAMES[k] for k in SETS[n.split(" +")[0]]], np.round(m[2027][0], 2))))


def ship():
    """Train on every dated deal, save the weights for the app and the test result, then check that the app's own code gives the same order."""
    from lotwise.engines import brokers as B
    db.pool.open(); S = load(); G = build(S); R, M = ranker(S, G, [0, 1, 2, 3]); old = rule(S, G); ids = sorted(set(R) & set(old)); hit = lambda v, k: round(100 * float(np.mean([v[i][0] <= k for i in ids])), 1)  # noqa: E731
    met = {"test": "walk-forward, announced sales since 2017, refitted every year on earlier deals", "deals": len(ids), "pairs": M[2027][2], "top_1_pct": hit(R, 1), "true_broker_in_top_3_pct": hit(R, 3), "top_10_pct": hit(R, 10), "old_rule_pct": hit(old, 3), "old_rule_top_1_pct": hit(old, 1)}
    v = f"pairs-{date.today()}"; W, T = (json.loads(Path(__file__).with_name(f"{n}.json").read_text()) for n in ("websites", "phones"))      # phones: each firm's public office number, from its own site (Dec 2026)
    B.STORE.write_text(json.dumps({"version": v, "kind": "logistic regression on pairs of deals", "facts": NAMES[:4], "weights": [round(float(x), 5) for x in M[2027][0]], "metrics": met, "websites": W, "phones": T}, indent=1))
    db.run("""INSERT INTO model_registry (name, version, kind, metrics, notes) VALUES ('broker_ranker', %s, 'trained', %s, 'models/brokers/pairs.py') ON CONFLICT (name) DO UPDATE SET version = excluded.version, kind = excluded.kind,
              metrics = excluded.metrics, notes = excluded.notes, updated_at = now() RETURNING name""", (v, db.J(met)))
    B.model.cache_clear(); F = [r["f"] for r in S]; ok = n = 0
    for i in range(len(S) - 60, len(S)):
        r = S[i]; past = [j for j in range(i) if np.isfinite(G[i, j, 0]) and not S[j]["closed"]]; best = {}
        for j, x in zip(past, G[i, past][:, :4] @ M[2027][0]): best[F[j]] = max(best.get(F[j], -1e9), x)
        rows = [{**S[j], "broker_firm": F[j], "sale_price": S[j]["p"], "age": (r["d"] - S[j]["d"]).days / 365.25} for j in past]
        n += 1; ok += [f["firm"] for f in B.rank(r["lat"], r["lon"], r["borough"], r["p"], rows)][:3] == sorted(best, key=lambda f: -best[f])[:3]
    print(met); print(f"app against test code: {ok} of {n} lists the same")


if __name__ == "__main__": ship() if "ship" in sys.argv else main()
