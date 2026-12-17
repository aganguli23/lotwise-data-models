"""Reads the factor tests and applies the rules written in factors.py. Saves err/factors/verdict.json"""
from factors import *
from factor_research import R as RES
def fdr(p):
    p = np.array(p); o = np.argsort(p); q = np.empty(len(p)); m = 1.
    for k in range(len(p) - 1, -1, -1): m = min(m, p[o[k]] * len(p) / (k + 1)); q[o[k]] = m
    return q
OBV = {1: {"latitude and longitude", "sale date", "buildable size", "density (max FAR)"}, 2: {"price vs fundamentals", "age of sale"}, 4: {"dist_km", "years_before", "size_gap"}}
def main():
    Z = pickle.load(open(OUT_ / "dev.pkl", "rb")); T_, E, d = Z["tasks"], Z["R"], Z["day"]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], d, side="right") + 2003; ERA = [(2007, 2009), (2010, 2012), (2013, 2015)]; rng = np.random.default_rng(0); V = {}
    met = lambda n, s: np.abs(E[n][0]) if s == 1 else E[n][2] if s == 2 else np.abs(E[n][1])
    def test(worse, better, m):
        x = (worse - better)[m]; ok = np.isfinite(x); x, y = x[ok], yr[m][ok]; nz = x[np.abs(x) > 1e-12]; b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1); er = [100 * float(x[(y >= a) & (y <= c)].mean()) for a, c in ERA]; return dict(gain=100 * float(x.mean()), lo=100 * float(np.quantile(b, .025)), hi=100 * float(np.quantile(b, .975)), p=float(wilcoxon(nz).pvalue) if len(nz) > 20 else 1., med=float(np.median(x)), eras=er, n=len(x))
    for s in (1, 2, 4):
        m = yr >= (2007 if s == 1 else 2008); rows_ = {}
        for n, (st, kind, f, _) in T_.items():
            if st != s or not f: continue
            r = rows_.setdefault(f, {}); base = met("full", s)
            if kind == "out": r["out"] = test(met(n, s), base, m); s != 4 and r.update(final=test(np.abs(E[n][1]), np.abs(E["full"][1]), yr >= 2008))
            elif kind == "add": r["out"] = test(base, met(n, s), m); r["new"] = True; s != 4 and r.update(final=test(np.abs(E["full"][1]), np.abs(E[n][1]), yr >= 2008))
            else: r["in"] = test(met(f"{s} base", s), met(n, s), m)
        grp = {1: GROUP1, 2: GROUP2, 4: GROUP4}[s]; single = [f for f in rows_ if f not in grp]
        for fam in (single, list(grp)):
            for k in ("out", "in"):
                fs = [f for f in fam if k in rows_[f]]
                for f, q in zip(fs, fdr([rows_[f][k]["p"] for f in fs])): rows_[f][k]["q"] = float(q)
        for f, r in rows_.items():
            good = lambda t: t["gain"] > 0 and t["q"] < .10 and sum(e > 0 for e in t["eras"]) >= 2; bad = lambda t: t["gain"] < 0 and t["q"] < .10 and sum(e < 0 for e in t["eras"]) >= 2
            r["data"] = [k for k in ("out", "in") if k in r and good(r[k])]; r["harm"] = bool("out" in r and bad(r["out"])); r["obvious"] = f in OBV[s]; r["group"] = f in grp; r["research"] = RES[s].get(f); new = r.get("new", False)
            r["pass"] = None if r["group"] else (bool(r["research"] or r["data"]) and not r["harm"] if new else bool(r["obvious"] or r["research"] or r["data"]))
        V[s] = rows_
        print(f"\nSTEP {s}" + " " * 34 + "left out: added error [95%], q, periods  |  alone: gain, q, periods  |  final value")
        for f, r in sorted(rows_.items(), key=lambda t: (t[1]["group"], t[1].get("new", False), -t[1].get("out", {}).get("gain", 0))):
            g = lambda t: f"{t['gain']:+.2f} [{t['lo']:+.2f},{t['hi']:+.2f}] q {t['q']:.3f} {sum(e > 0 for e in t['eras'])}/3" if t else "-"; print(f"  {('NEW ' if r.get('new') else 'GROUP ' if r['group'] else '') + f:44s} {g(r.get('out')):42s} | {g(r.get('in')):42s} | " + (f"{r['final']['gain']:+.2f} p {r['final']['p']:.2f}" if "final" in r else "") + f" | {'obvious ' if r['obvious'] else ''}{'research ' if r['research'] else ''}{'data:' + '+'.join(r['data']) if r['data'] else ''}{' HARM' if r['harm'] else ''} -> {'group' if r['pass'] is None else 'KEEP' if r['pass'] else 'out'}")
    json.dump(V, open(OUT_ / "verdict.json", "w"), indent=1)
if __name__ == "__main__": main()
