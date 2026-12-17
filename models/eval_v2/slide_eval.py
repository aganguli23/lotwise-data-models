"""v1 vs v2 on the same held-out sales and the same baseline (for the model summary slide, 2026-12-10).

Held-out set: every cleaned development-site sale dated 2024-12-13 or later that both models can value (v1 only values sales
with 5 comps inside 2 years). Both models were trained on older sales only.
  v1  final_simple as submitted: k-means (16 segments) gate + linear regression comp picker   (v1_preds.json)
  v2  final: hand-set appraisal score + CatBoost correction comp picker                         (f_live.json)
  baseline  5 random eligible comps, 20 draws per sale, errors averaged over draws               (f_random.json)
Metrics on land $/BSF: median absolute % error, share within 25%, R2 of log $/BSF, paired Wilcoxon p-values, bootstrap CI.
User terms: the dollar miss on each sale (|predicted - actual| $/BSF x the sale's buildable SF).
Drift: v2 and v1 error by quarter after the training cutoff, which sets the retraining cadence.
Run with lotwise/final/models/.venv (needs the local lotwise DB for sale prices)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import psycopg
from scipy import stats

H = Path(__file__).parent
v1 = json.load(open(H / "v1_preds.json"))["preds"]
v2 = {p["sale_id"]: p for p in json.load(open(H / "f_live.json"))["preds"] if p["ok"]}
rnd = {p["sale_id"]: p for p in json.load(open(H / "f_random.json"))["preds"] if p["ok"]}
ids = sorted(set(v1) & set(v2) & set(rnd))
with psycopg.connect("postgresql:///lotwise") as cx:
    bsf = dict(cx.execute("SELECT sale_id, bsf FROM dev_site_sales WHERE sale_id = ANY(%s)", (ids,)).fetchall())
act = np.array([v2[i]["actual"] for i in ids])
B = np.array([float(bsf[i]) for i in ids])
P = {"v1": np.array([v1[i]["pred"] for i in ids]), "v2": np.array([v2[i]["pred"] for i in ids])}
D = np.array([rnd[i]["pred_draws"] for i in ids])                    # sales x draws
ABS = {k: np.abs(np.log(p / act)) for k, p in P.items()}
ABS["random"] = np.abs(np.log(D / act[:, None])).mean(1)
DOL = {k: np.abs(p - act) * B for k, p in P.items()}
DOL["random"] = (np.abs(D - act[:, None]) * B[:, None]).mean(1)
LOGP = {**{k: np.log(p) for k, p in P.items()}, "random": np.log(D).mean(1)}
la = np.log(act)
pct = lambda e: 100 * np.expm1(np.median(e))  # noqa: E731
rng = np.random.default_rng(7)
out = {"n": len(ids), "from": "2024-12-13", "to": max(v2[i]["sale_date"] for i in ids), "models": {}}
for k in ("v1", "v2", "random"):
    e = ABS[k]
    out["models"][k] = {"median_abs_pct_err": round(pct(e), 1), "within_25pct": round(100 * float((np.expm1(e) <= .25).mean()), 1),
                        "r2_log": round(1 - ((la - LOGP[k]) ** 2).sum() / ((la - la.mean()) ** 2).sum(), 3),
                        "median_dollar_miss": round(float(np.median(DOL[k]))), "mean_dollar_miss": round(float(DOL[k].mean()))}
out["median_sale_price"] = round(float(np.median(act * B)))
out["tests"] = {}
for a, b in (("v2", "v1"), ("v2", "random"), ("v1", "random")):
    x, y = ABS[a], ABS[b]
    boot = [np.median(x[s]) - np.median(y[s]) for s in (rng.integers(0, len(x), len(x)) for _ in range(4000))]
    out["tests"][f"{a}_vs_{b}"] = {"wilcoxon_p": float(f"{stats.wilcoxon(x, y).pvalue:.3g}"),
                                   "median_log_err_diff_ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
                                   "share_closer_pct": round(100 * float((x < y).mean()), 1),
                                   "dollar_saved_per_valuation_median": round(float(np.median(DOL[b] - DOL[a])))}
q = defaultdict(list)
for j, i in enumerate(ids):
    d = v2[i]["sale_date"]
    q[f"{d[:4]} Q{(int(d[5:7]) - 1) // 3 + 1}"].append(j)
out["by_quarter"] = [{"quarter": k, "n": len(js), **{m: round(pct(ABS[m][js]), 1) for m in ("v1", "v2", "random")}} for k, js in sorted(q.items())]
boro = defaultdict(list)
for j, i in enumerate(ids):
    boro[v2[i]["borough"]].append(j)
out["by_borough"] = [{"borough": k, "n": len(js), **{m: round(pct(ABS[m][js]), 1) for m in ("v1", "v2", "random")}} for k, js in sorted(boro.items())]
# drift: does v2's error grow with time since its training cutoff? slope of abs log error on months since 2024-12-13
months = np.array([(int(v2[i]["sale_date"][:4]) - 2024) * 12 + int(v2[i]["sale_date"][5:7]) - 12 for i in ids])
for m in ("v1", "v2"):
    r = stats.linregress(months, ABS[m])
    out[f"drift_{m}"] = {"slope_log_err_per_month": round(float(r.slope), 5), "p": float(f"{r.pvalue:.3g}"),
                         "pct_points_per_year": round(100 * float(r.slope) * 12, 2)}
json.dump(out, open(H / "slide_eval.json", "w"), indent=1)
print(json.dumps(out, indent=1))
