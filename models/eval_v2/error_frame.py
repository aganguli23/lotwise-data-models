"""Out-of-sample errors of the live design (hand-set + CatBoost, sales from 2016, 90 day lead) with every factor we could explain them by.
Discovery = sales 2019 to mid Sep 2024, each priced by a model trained only on earlier sales. Confirmation = the Dec 13, 2024+ test sales.
All factors are as of the valuation date. Args like lead_time_test.py: <dir> 90 0 2016 2016. Writes pipelines/.cache/err/frame.pkl"""
import bisect, json, pickle, re
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
import lead_time_test as L, fast_calibrate as FC
from lotwise.engines import comps as C
LEAD = 90; E = Path(L.DIR).parent / "err"; day = lambda s: (date.fromisoformat(s[:10]) - L.D0).days
num = lambda v: float(re.sub(r"[^\d.]", "", str(v)) or 0) if v is not None else 0.
GRP = lambda c: {"A": "house", "B": "house", "C": "walkup", "D": "elevator", "S": "mixed", "V": "vacant", "G": "garage", "E": "industrial", "F": "industrial", "K": "retail", "O": "office", "M": "church/inst", "W": "church/inst", "I": "church/inst", "H": "hotel"}.get(str(c or " ")[0], "other")

def main():
    tr, te, v, A = L.split(LEAD); qs = tr + te
    cuts = [L.D(y, 1, 1) for y in range(2019, 2025)] + [L.CUT]; blocks = list(zip(cuts, cuts[1:] + [10 ** 9])); jobs = []
    for lo, hi in blocks:
        past = [q for q in tr if q["day"] < lo - LEAD and A["permit_day"][q["i"]] < lo - LEAD]; now = [q for q in qs if lo <= q["day"] < hi]
        jobs += [(past, now, s) for s in range(3)]
    def job(j): f, *_ = L.fit_cat(j[0], int(len(j[0]) * .85), L.ALL, 1, j[2]); return [(q, f(q)) for q in j[1]]
    S = defaultdict(list); import os; cf = E / "scores.pkl"; fast = os.environ.get("FAST")
    if not fast and cf.exists():
        K = pickle.load(open(cf, "rb"))
        for q in qs:
            if str(A["sale_id"][q["i"]]) in K: S[q["i"]] = [(q, x) for x in K[str(A["sale_id"][q["i"]])]]
    elif fast:
        for q in qs:
            if q["day"] >= cuts[0]: S[q["i"]].append((q, q["h"]))
    else:
        for j in jobs:
            for q, s in job(j): S[q["i"]].append((q, s))
        pickle.dump({str(A["sale_id"][i]): [b for _, b in x] for i, x in S.items()}, open(cf, "wb"))
    print("priced", len(S), flush=True)
    PT = {r["sale_id"]: r["permit_types"] for r in FC.db.all("SELECT sale_id, permit_types FROM dev_site_sales")}; R = A["rows"]; ly = np.log(np.maximum(A["ppbsf"], 1))
    # ---- building facts from the sale records, then every sale for local building prices and the lot's own last sale
    sales = json.load(open(E / "sales.json")); fact, own = {}, defaultdict(list)
    for r in sales:
        b = str(r.get("bbl") or "").split(".")[0]; p, g, d = num(r["sale_price"]), num(r.get("gross_square_feet")), day(r["sale_date"]); c = str(r.get("building_class_at_time_of") or "")
        fact[b, d] = (g, num(r.get("year_built")), num(r.get("residential_units")), num(r.get("total_units")), c)
        if p > 100000: own[b].append((d, p))
    coord = {str(r["bbl"]).split(".")[0]: (float(r["latitude"]), float(r["longitude"])) for r in json.load(open(E.parent / "pluto_full.json")) if r.get("latitude")}
    loc = {}; tmp = defaultdict(list)
    for r in sales:
        b = str(r.get("bbl") or "").split(".")[0]; p, g = num(r["sale_price"]), num(r.get("gross_square_feet")); c = str(r.get("building_class_at_time_of") or "")
        if p > 100000 and g > 300 and not c.startswith("R") and 30 < p / g < 5000 and b in coord: tmp[b[0]].append((day(r["sale_date"]), *coord[b], np.log(p / g), GRP(c)))
    for k, x in tmp.items(): loc[k] = (np.array([t[:4] for t in x], float), np.array([t[4] for t in x]))
    roll = defaultdict(list)
    for r in json.load(open(E / "roll_new.json")):
        if r.get("extracrdt"): roll[r["parid"]].append((day(r["extracrdt"]), num(r["curmkttot"]), num(r["curmktland"]), num(r["gross_sqft"]), num(r["yrbuilt"]), str(r.get("owner") or ""), r.get("bldg_class")))
    for r in json.load(open(E / "roll_old.json")):
        y = int(r["year"][:4]); roll[r["bble"][:10]].append((L.D(y, 6, 1), num(r["fullval"]), num(r["avland"]) / .45, 0, 0, "", r.get("bldgcl")))
    for x in roll.values(): x.sort(key=lambda t: t[0])
    def rolled(b, d):
        x = [t for t in roll.get(b, []) if t[0] < d and t[1] > 0]; return x[-1] if x else None
    dg = [l.split(",") for l in (E / "dgs10.csv").read_text().splitlines()[1:]]; dg = [(day(a), float(b)) for a, b in dg if b not in ("", ".")]; dd = [a for a, _ in dg]
    rate = lambda d: dg[max(bisect.bisect_left(dd, d) - 1, 0)][1]
    T = __import__("adjustment_test").trends(A, qs); bsf, far, front, land = A["bsf"], A["far"], np.maximum(A["front"], 10), A["bsf"] / np.maximum(A["far"], .1)
    def built(i):                                    # what stands on the lot(s) when sold: the sale record, else the last roll before the valuation
        d = int(A["day"][i]); f = fact.get((A["bbl"][i], d)); r = rolled(A["bbl"][i], d - LEAD)
        if d - LEAD >= L.D(2022, 2, 1): f = None      # from 2022 the rolls carry building facts: use only what was published before the valuation
        g = (f[0] if f else 0) or (r[3] if r else 0)
        return g, (f[1] if f and f[1] > 1800 else (r[4] if r and r[4] > 1800 else 0)), (f[2] if f else 0), GRP(R[i]["bldgclass_at_sale"])
    BU = {i: built(i) for i in range(len(R))}
    out = []
    for i, x in S.items():
        q = x[0][0]; s = np.mean([b for _, b in x], 0); o = np.argsort(-s, kind="stable")[:5]; w = np.exp((s[o] - s[o].max()) / .6); w /= w.sum(); c = q["c"][o]; d = q["day"]; t = d - LEAD
        p = float(np.mean([L.err(q, b) for _, b in x])) + ly[i]        # mean of the seeds' log predictions
        g, yb, ru, grp = BU[i]; r = rolled(A["bbl"][i], t); lv = FC.G["levels"][t].get(A["nta"][i]); W_ = lambda a: float(w @ a)
        prior = [z for z in own.get(A["bbl"][i], []) if z[0] < t]; prior = max(prior) if prior else None
        bld = np.nan
        if g > 300 and grp not in ("vacant",):
            X, G = loc[A["bbl"][i][0]]; m = (X[:, 0] < t) & (X[:, 0] >= t - 730) & (G == grp); k = np.nonzero(m)[0]
            if len(k) >= 5: km = np.hypot((X[k, 1] - A["lat"][i]) * 111.2, (X[k, 2] - A["lon"][i]) * 84.3); bld = float(np.median(X[k[np.argsort(km)[:15]], 3])) + np.log(g) - np.log(bsf[i])
        cr = []                                      # comps' price to assessment ratios -> an assessment based value
        for j in c:
            rj = rolled(A["bbl"][j], int(A["day"][j]))
            if rj: cr.append(ly[j] + np.log(bsf[j]) - np.log(rj[1]))
        ow = r[5].upper() if r else ""
        out.append({"id": str(A["sale_id"][i]), "day": d, "test": d >= L.CUT, "boro": A["boro"][i], "nta": A["nta"][i], "lat": A["lat"][i], "lon": A["lon"][i], "act": ly[i], "pred": p, "core": bool(not A["flagged"][i] and A["rezoned"][i] <= t),
            "c_y": ly[c], "c_w": w, "c_lbsf": np.log(bsf[c]),
            "X": {"log buildable SF": np.log(bsf[i]), "max FAR": far[i], "log lot SF": np.log(land[i]), "log frontage": np.log(front[i]), "lot depth": land[i] / front[i], "lots in the sale": A["lots"][i], "subway distance": A["subway"][i], "foot traffic": np.log(A["ped"][i] + 100), "MIH area": A["mih"][i],
                  "manufacturing zoning": float(A["family"][i] == "Manufacturing"), "commercial zoning": float(A["family"][i] == "Commercial"), "residential zoning": float(A["family"][i] == "Residential"), "km to Midtown": float(np.hypot((A["lat"][i] - 40.7549) * 111.2, (A["lon"][i] + 73.984) * 84.3)),
                  "built SF / buildable SF": g / bsf[i], "no building (vacant)": float(grp == "vacant" or g < 100), "building age": (2000 + d / 365.25 - yb) if yb else np.nan, "home units": ru, **{f"class: {k}": float(grp == k) for k in ("house", "walkup", "elevator", "mixed", "garage", "industrial", "retail", "office", "church/inst", "hotel")},
                  "as-is building value vs estimate": bld - p, "assessed value vs estimate": np.log(r[1] / bsf[i]) - p if r else np.nan, "assessment-ratio value vs estimate": np.median(cr) + np.log(r[1] / bsf[i]) - p if r and len(cr) >= 3 else np.nan, "assessed land share": r[2] / r[1] if r and r[2] else np.nan,
                  "own last sale vs estimate": np.log(prior[1] / bsf[i]) - p if prior else np.nan, "years since own last sale": (t - prior[0]) / 365.25 if prior else np.nan, "sold in last 3 years": float(bool(prior and t - prior[0] < 1095)),
                  "owner: company": float(bool(re.search(r"LLC|CORP|INC|REALTY|ASSOC|L\.?P\b", ow))) if ow else np.nan, "owner: church or nonprofit": float(bool(re.search(r"CHURCH|TEMPLE|CONGREG|FOUNDATION|SOCIETY|MINISTR", ow))) if ow else np.nan, "owner: estate or trust": float(bool(re.search(r"ESTATE OF|TRUST|EXECUT", ow))) if ow else np.nan,
                  "borough price trend": T.get((A["boro"][i], t // 30), 0.), "10yr rate": rate(t), "10yr rate change since comps": rate(t) - W_(np.array([rate(int(A["day"][j])) for j in c])), "calendar time": d / 365.25,
                  "our estimate ($/BSF)": p, "neighborhood level vs estimate": np.log(lv) - p if lv else np.nan, "size vs comps (log BSF)": np.log(bsf[i]) - W_(np.log(bsf[c])), "FAR vs comps": far[i] - W_(far[c]), "frontage vs comps": np.log(front[i]) - W_(np.log(front[c])),
                  "lot SF vs comps": np.log(land[i]) - W_(np.log(land[c])), "built ratio vs comps": min(g / bsf[i], 3) - W_(np.array([min(BU[j][0] / bsf[j], 3) for j in c])), "vacant vs comps": float(grp == "vacant") - W_(A["vacant"][c]), "share of comps in same class": W_(np.array([BU[j][3] == grp for j in c], float)),
                  "distance to comps (km)": W_(np.hypot((A["lat"][c] - A["lat"][i]) * 111.2, (A["lon"][c] - A["lon"][i]) * 84.3)), "age of comps (years)": W_((t - A["day"][c]) / 365.25), "comps disagree (spread)": float(np.sqrt(w @ (ly[c] - w @ ly[c]) ** 2)), "eligible sales nearby": np.log(len(q["c"]))},
            "later": {"new building filed (vs demolition only)": float("NB" in (PT.get(R[i]["sale_id"]) or "")), "years until permit": min((A["permit_day"][i] - d) / 365.25, 8)}})
    pickle.dump(out, open(E / "frame.pkl", "wb")); print(len(out), "rows", sum(o["test"] for o in out), "test"); e = np.array([o["pred"] - o["act"] for o in out if o["core"]]); t = np.array([o["test"] for o in out if o["core"]])
    for n, m in (("discovery", ~t), ("test", t)): print(n, m.sum(), "miss %.1f mean abs log %.4f lean %+.1f" % (L.med(e[m]), np.abs(e[m]).mean(), 100 * np.expm1(np.median(e[m]))))

if __name__ == "__main__": main()
