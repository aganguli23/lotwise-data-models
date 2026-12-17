"""Train the referral matcher from handoff outcomes and export it as pure Python.

Labels come from referral_handoffs.status, which the team updates in Admin -> Referral partners -> handoffs
(logged -> contacted -> engaged / declined). Features are exactly lotwise/referrals.py:features(), so desk research
(specialties, boroughs, deal history in partner_deals) directly improves both the rules and the trained model.

  cd lotwise/final/api && .venv/bin/python ../models/train_referral_matcher.py --dry-run
  ../models/.venv/bin/python ../models/train_referral_matcher.py --activate
"""
import argparse
import json
import sys
from datetime import date

from _common import MODEL_STORE, open_db

db = open_db()
from lotwise import referrals  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--activate", action="store_true")
a = ap.parse_args()
rows = db.all("""SELECT h.status, p.*, v.subject, v.structure, (SELECT count(*) FROM partner_deals d WHERE d.partner_id = p.id) deals
                 FROM referral_handoffs h JOIN partners p ON p.id = h.partner_id
                 JOIN referral_optins o ON o.id = h.optin_id LEFT JOIN valuations v ON v.id = o.valuation_id
                 WHERE h.status IN ('engaged', 'declined', 'contacted')""")
X, y = [], []
for r in rows:
    f = referrals.features(r, r["subject"] or {}, [r["structure"] or "fee"])
    X.append([f[k] for k in sorted(f)]); y.append(1 if r["status"] == "engaged" else 0)
print(json.dumps({"labeled_handoffs": len(y), "positives": sum(y)}))
if a.dry_run:
    sys.exit()
if len(set(y)) < 2 or len(y) < 30:
    sys.exit("Need at least 30 labeled handoffs with both outcomes; keep using rules-v1 until then.")
from sklearn.linear_model import LogisticRegression  # noqa: E402

keys = sorted(referrals.features({"partner_type": "x"}, {}, ["fee"]))
m = LogisticRegression(max_iter=1000).fit(X, y)
coef = dict(zip(keys, m.coef_[0].round(5).tolist()))
MODEL_STORE.mkdir(exist_ok=True)
(MODEL_STORE / "referral_matcher.py").write_text(
    f'"""Trained referral matcher (logistic regression), exported {date.today()}."""\n'
    f"COEF = {json.dumps(coef)}\nINTERCEPT = {float(m.intercept_[0])}\n\n\n"
    "def score(features: dict) -> float:\n    return INTERCEPT + sum(COEF[k] * float(features.get(k, 0)) for k in COEF)\n")
print(json.dumps(coef, indent=2))
if a.activate:
    db.run("""INSERT INTO model_registry (name, version, kind, active, metrics, updated_at) VALUES ('referral_matcher', %s, 'trained', true, %s, now())
              ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = 'trained', active = true, metrics = EXCLUDED.metrics,
              updated_at = now()""", (f"logreg-{date.today()}", db.J({"n": len(y)})))
