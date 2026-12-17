"""Compare price accuracy: final (CatBoost comp ranker) vs final_simple (regression comp picker), same test sales.

Reads the two eval_price_mn_bk.py outputs, keeps the sales both apps could value, and reports for Manhattan, Brooklyn and
both together: median |log error|, typical miss, share within 25%, RMSE (log), R^2 of predicted vs actual (log $/BSF),
bias, and a paired Wilcoxon signed-rank test on the absolute errors (two-sided, plus each one-sided direction), the share of
sales where each is closer, and a bootstrap 95% interval for the difference in median |log error|.

  python compare_price_accuracy.py final_preds.json simple_preds.json out.json
"""
import json
import sys

import numpy as np
from scipy import stats


def metrics(pred, act):
    e = np.log(pred) - np.log(act)
    ae = np.abs(e)
    la = np.log(act)
    return {"n": int(len(e)), "median_abs_log_error": round(float(np.median(ae)), 4),
            "typical_miss_pct": round(float(np.expm1(np.median(ae))) * 100, 1),
            "within_25pct": round(float((np.abs(np.expm1(e)) <= 0.25).mean()) * 100, 1),
            "rmse_log": round(float(np.sqrt((e ** 2).mean())), 4), "bias_median_log": round(float(np.median(e)), 4),
            "r2_log": round(float(1 - (e ** 2).sum() / ((la - la.mean()) ** 2).sum()), 4)}


def paired(pa, pb, act, seed=7):
    ea, eb = np.abs(np.log(pa / act)), np.abs(np.log(pb / act))
    d = ea - eb
    rng = np.random.default_rng(seed)
    boot = [np.median(ea[i]) - np.median(eb[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(4000))]
    nz = d[d != 0]
    return {"final_closer_pct": round(float((ea < eb).mean()) * 100, 1), "simple_closer_pct": round(float((eb < ea).mean()) * 100, 1),
            "ties_pct": round(float((ea == eb).mean()) * 100, 1),
            "wilcoxon_p_two_sided": float(stats.wilcoxon(ea, eb).pvalue) if len(nz) else None,
            "wilcoxon_p_final_better": float(stats.wilcoxon(ea, eb, alternative="less").pvalue) if len(nz) else None,
            "wilcoxon_p_simple_better": float(stats.wilcoxon(eb, ea, alternative="less").pvalue) if len(nz) else None,
            "median_abs_err_diff_final_minus_simple": round(float(np.median(ea) - np.median(eb)), 4),
            "bootstrap_95ci_diff": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}


def main():
    A, B = (json.load(open(f)) for f in sys.argv[1:3])
    a = {p["sale_id"]: p for p in A["preds"] if p["ok"]}
    b = {p["sale_id"]: p for p in B["preds"] if p["ok"]}
    ids = sorted(set(a) & set(b), key=lambda i: (a[i]["sale_date"], i))
    out = {"test_from": A["from"], "final_ranker": A["comp_ranker"], "simple_ranker": B["comp_ranker"],
           "test_sales": A["sales"], "valued_by_final": len(a), "valued_by_simple": len(b), "valued_by_both": len(ids)}
    for kind in ("pre", "live"):
        res = {}
        for name, keep in (("Manhattan + Brooklyn", lambda p: True), ("Manhattan", lambda p: p["borough"] == "Manhattan"),
                           ("Brooklyn", lambda p: p["borough"] == "Brooklyn")):
            s = [i for i in ids if keep(a[i])]
            if len(s) < 5:
                continue
            act = np.array([a[i]["actual"] for i in s])
            pa = np.array([a[i][f"pred_{kind}"] for i in s])
            pb = np.array([b[i][f"pred_{kind}"] for i in s])
            res[name] = {"final_catboost": metrics(pa, act), "final_simple_regression": metrics(pb, act), "paired": paired(pa, pb, act),
                         "same_5_comps_pct": round(100 * float(np.mean([set(a[i]["comps"]) == set(b[i]["comps"]) for i in s])), 1)}
        out[f"multiples_{kind}"] = res
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
