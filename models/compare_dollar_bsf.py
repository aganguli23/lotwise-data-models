"""final (CatBoost picker) vs final_simple (regression picker): held-out $/BSF accuracy on the same test sales.

Reads two eval_dollar_bsf.py outputs, keeps the sales both apps valued, and reports per group (all boroughs, Manhattan +
Brooklyn, each borough): typical miss (median |log error| as a %), share within 25%, bias, and a paired Wilcoxon test with
a bootstrap 95% interval on the difference in median |log error|.

  python compare_dollar_bsf.py final.json simple.json out.json"""
import json
import sys

import numpy as np
from scipy import stats


def metrics(pred, act):
    e = np.log(pred) - np.log(act)
    return {"n": int(len(e)), "typical_miss_pct": round(float(np.expm1(np.median(np.abs(e)))) * 100, 1),
            "median_abs_log_error": round(float(np.median(np.abs(e))), 4),
            "within_25pct": round(float((np.abs(np.expm1(e)) <= 0.25).mean()) * 100, 1),
            "bias_pct": round(float(np.expm1(np.median(e))) * 100, 1)}


def paired(pa, pb, act, seed=7):
    ea, eb = np.abs(np.log(pa / act)), np.abs(np.log(pb / act))
    rng = np.random.default_rng(seed)
    boot = [np.median(ea[i]) - np.median(eb[i]) for i in (rng.integers(0, len(ea), len(ea)) for _ in range(4000))]
    nz = (ea - eb) != 0
    return {"final_closer_pct": round(float((ea < eb).mean()) * 100, 1),
            "wilcoxon_p": float(stats.wilcoxon(ea, eb).pvalue) if nz.any() else None,
            "diff_final_minus_simple": round(float(np.median(ea) - np.median(eb)), 4),
            "bootstrap_95ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}


def main():
    A, B = (json.load(open(f)) for f in sys.argv[1:3])
    a = {p["sale_id"]: p for p in A["preds"] if p["ok"]}
    b = {p["sale_id"]: p for p in B["preds"] if p["ok"]}
    ids = sorted(set(a) & set(b))
    out = {"test_from": A["from"], "final_picker": A["picker"], "simple_picker": B["picker"], "test_sales": A["sales"],
           "valued_by_final": len(a), "valued_by_simple": len(b), "valued_by_both": len(ids), "groups": {}}
    groups = [("All boroughs", lambda p: True), ("Manhattan + Brooklyn", lambda p: p["borough"] in ("Manhattan", "Brooklyn"))]
    groups += [(bo, (lambda bo: lambda p: p["borough"] == bo)(bo)) for bo in ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")]
    for name, keep in groups:
        s = [i for i in ids if keep(a[i])]
        if len(s) < 5:
            continue
        act = np.array([a[i]["actual"] for i in s])
        pa, pb = np.array([a[i]["pred"] for i in s]), np.array([b[i]["pred"] for i in s])
        out["groups"][name] = {"final": metrics(pa, act), "final_simple": metrics(pb, act), "paired": paired(pa, pb, act)}
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
