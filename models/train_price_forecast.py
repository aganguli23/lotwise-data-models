"""Hybrid price forecast scaffold: LSTM on the quarterly $/BSF index + linear trend + formula blend.

Input: market_index (area x quarter median $/BSF and sale counts, rebuilt by pipelines/build_db.py --steps market).
Output: model_store/price_forecast.json (per-area forecasts for the next N quarters and blend weights) and
valuation_snapshots (historical $/BSF per BBL, for valuation history). The admin Market tab shows forecasts once
model_registry.price_forecast is kind='trained'.

This is deliberately a scaffold: the window, architecture and blend weights are yours to set during training.
  cd lotwise/final/api && .venv/bin/python ../models/train_price_forecast.py --dry-run
  ../models/.venv/bin/python ../models/train_price_forecast.py --horizon 8 --activate
"""
import argparse
import json
import sys
from datetime import date

from _common import MODEL_STORE, open_db

db = open_db()
ap = argparse.ArgumentParser()
ap.add_argument("--horizon", type=int, default=8)
ap.add_argument("--window", type=int, default=8)
ap.add_argument("--min-sales", type=int, default=5, help="drop quarters with fewer sales (noisy medians)")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--activate", action="store_true")
a = ap.parse_args()

series = {}
for r in db.all("SELECT area, period, median_ppbsf, n_sales FROM market_index WHERE period LIKE '%%Q%%' ORDER BY area, period"):
    if r["n_sales"] >= a.min_sales:
        series.setdefault(r["area"], []).append((r["period"], float(r["median_ppbsf"])))
usable = {k: v for k, v in series.items() if len(v) >= a.window + 4}
print(json.dumps({"areas_with_series": len(series), "areas_long_enough": sorted(usable),
                  "quarters_per_area": {k: len(v) for k, v in usable.items()}}, indent=2))
if a.dry_run:
    sys.exit()
try:
    import numpy as np
    import torch
except ImportError:
    sys.exit("pip install -r models/requirements.txt in a separate venv first")


class LSTM(torch.nn.Module):
    def __init__(self, h=16):
        super().__init__()
        self.lstm, self.head = torch.nn.LSTM(1, h, batch_first=True), torch.nn.Linear(h, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


out = {"trained": date.today().isoformat(), "horizon": a.horizon, "areas": {}}
for area, pts in usable.items():
    y = np.log([p for _, p in pts])
    mu, sd = y.mean(), y.std() or 1.0
    z = (y - mu) / sd
    X = np.stack([z[i:i + a.window] for i in range(len(z) - a.window)])[..., None]
    T = z[a.window:][:, None]
    net, opt = LSTM(), None
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(torch.tensor(X, dtype=torch.float32)), torch.tensor(T, dtype=torch.float32))
        loss.backward(); opt.step()
    hist, lstm_fc = list(z), []
    for _ in range(a.horizon):
        nxt = net(torch.tensor(np.array(hist[-a.window:])[None, :, None], dtype=torch.float32)).item()
        hist.append(nxt); lstm_fc.append(nxt)
    t = np.arange(len(y)); slope, icpt = np.polyfit(t, y, 1)
    lin_fc = [(icpt + slope * (len(y) + h) - mu) / sd for h in range(a.horizon)]
    formula_fc = [z[-4:].mean()] * a.horizon                       # placeholder "formula" leg: trailing-year level
    w = {"lstm": 0.5, "linear": 0.3, "formula": 0.2}               # set from validation during training
    blend = [w["lstm"] * l + w["linear"] * r + w["formula"] * f for l, r, f in zip(lstm_fc, lin_fc, formula_fc)]
    out["areas"][area] = {"last_period": pts[-1][0], "forecast_ppbsf": [round(float(np.exp(b * sd + mu)), 2) for b in blend],
                          "weights": w, "train_mse": float(loss.item())}
MODEL_STORE.mkdir(exist_ok=True)
(MODEL_STORE / "price_forecast.json").write_text(json.dumps(out, indent=2))
print(f"wrote forecasts for {len(out['areas'])} areas")
if a.activate:
    db.run("""INSERT INTO model_registry (name, version, kind, active, updated_at) VALUES ('price_forecast', %s, 'trained', true, now())
              ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, kind = 'trained', active = true, updated_at = now()""",
           (f"hybrid-lstm-{date.today()}",))
