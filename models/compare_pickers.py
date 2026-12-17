"""Held-out $/BSF accuracy of several pickers on the same test sales (eval_dollar_bsf.py outputs).

  python compare_pickers.py out.json name1=preds1.json name2=preds2.json ... [--ref name1]

Keeps the sales every system valued. Per group (all boroughs, Manhattan + Brooklyn, each borough): typical miss (median
|log error| as a %), share within 25%, bias. A random picker's error per sale is its mean over its draws. Paired Wilcoxon
tests and bootstrap 95% intervals compare the reference system (--ref, default the first) with each other one."""
import json
import sys

import numpy as np
from scipy import stats


def errs(p):
    if "pred_draws" in p:
        return float(np.mean([abs(np.log(x / p["actual"])) for x in p["pred_draws"]])), None
    e = float(np.log(p["pred"] / p["actual"]))
    return abs(e), e


def main():
    args = [x for x in sys.argv[2:] if not x.startswith("--")]
    ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else None
    args = [x for x in args if x != ref]
    sysd = {}
    for a in args:
        name, path = a.split("=", 1)
        sysd[name] = {p["sale_id"]: p for p in json.load(open(path))["preds"] if p["ok"]}
    names = list(sysd)
    ref = ref or names[0]
    ids = sorted(set.intersection(*[set(v) for v in sysd.values()]))
    groups = [("All boroughs", lambda p: True), ("Manhattan + Brooklyn", lambda p: p["borough"] in ("Manhattan", "Brooklyn"))]
    groups += [(b, (lambda b: lambda p: p["borough"] == b)(b)) for b in ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")]
    out = {"common_sales": len(ids), "valued": {n: len(v) for n, v in sysd.items()}, "reference": ref, "groups": {}}
    rng = np.random.default_rng(7)
    for g, keep in groups:
        s = [i for i in ids if keep(sysd[ref][i])]
        if len(s) < 5:
            continue
        E = {n: np.array([errs(sysd[n][i])[0] for i in s]) for n in names}
        row = {"n": len(s)}
        for n in names:
            signed = [errs(sysd[n][i])[1] for i in s]
            row[n] = {"typical_miss_pct": round(float(np.expm1(np.median(E[n]))) * 100, 1),
                      "within_25pct": round(float((np.expm1(E[n]) <= 0.25).mean()) * 100, 1),
                      "bias_pct": round(float(np.expm1(np.median(signed))) * 100, 1) if None not in signed else None}
        for n in names:
            if n == ref:
                continue
            a, b = E[ref], E[n]
            boot = [np.median(a[k]) - np.median(b[k]) for k in (rng.integers(0, len(a), len(a)) for _ in range(3000))]
            row[f"{ref}_vs_{n}"] = {"wilcoxon_p": float(stats.wilcoxon(a, b).pvalue) if np.any(a != b) else None,
                                    "diff_median_abs_log": round(float(np.median(a) - np.median(b)), 4),
                                    "bootstrap_95ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
                                    f"{ref}_closer_pct": round(float((a < b).mean()) * 100, 1)}
        out["groups"][g] = row
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
