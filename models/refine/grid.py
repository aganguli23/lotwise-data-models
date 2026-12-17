"""The comp grid (2026-12-14): pick 4 to 8 real sales, adjust each for how it differs from the site, average them by weight.
Shared by lab.py (experiments on pre-test years), final.py (locked design, test) and ship.py.

  fundamentals  log $/BSF a lot's own facts suggest, always scored by a model trained on earlier sales only
  logic         points an appraiser would give each gap: strong (location, fundamentals), medium (size, age, valuation), light (the rest)
  weights       regression on the gaps that starts at those points and is pulled back to them (ridge toward the logic, not toward zero), no
                gap may ever count in a comp's favor
  adjustment    a comp's $/BSF moves part of the way for its fundamentals gap, limited like an appraiser's grid"""
import pickle
import numpy as np
from scipy.optimize import minimize
import core as K, stage2 as S2
from core import A, PAIR, P, CUT, LEAD, D, med
F = len(PAIR); GAPS = ["dist_km", "price_level_gap", "fundamentals_gap", "size_gap", "years_before", "assess_gap", "asis_gap", "built_gap", "lots_in_sale", "permit_lag", "same_family"]
LOGIC = dict(zip(GAPS, (.4, .4, .4, .25, .25, .25, .25, .1, .1, .1, -.1)))          # per standard deviation of each gap, fixed before any fitting
COL = [F if g == "fundamentals_gap" else P[g] for g in GAPS]; B0 = np.array([LOGIC[g] for g in GAPS]); T = .6

def data(test=False):
    K.load(2010); Q = K.queries(); day = np.array([q["t"] + LEAD for q in Q]); known = np.array([max(q["t"] + LEAD, A["permit"][q["i"]]) for q in Q]); return Q, day, known

def prep(Q, h, cap_km, lam, lim, years=None):
    """candidates inside the distance cap, adjusted prices, gap matrix"""
    out = []
    for q in Q:
        d = q["X"][:, P["dist_km"]]; m = d <= cap_km; c = q["c"][m]; g = h[q["i"]] - h[c]; g = np.where(np.isfinite(g), g, 0.); g0 = np.where(np.isfinite(h[c]) & np.isfinite(h[q["i"]]), np.abs(g), .35)
        X = np.column_stack([q["X"][m][:, :F], g0])[:, COL].astype(float); adj = lim * np.tanh(lam * g / lim) if lim else lam * g
        out.append({"i": q["i"], "t": q["t"], "c": c, "X": X, "y": q["y"][m] + adj, "raw": q["y"][m], "adj": adj, "a": q["a"], "g": g})
    return out

def fit(tr, l2, prior=True, signs=True, T_=T):
    tr = [q for q in tr if len(q["c"]) >= 4]; n = np.array([len(q["c"]) for q in tr]); X = np.concatenate([q["X"] for q in tr]); y = np.concatenate([q["y"] for q in tr]); a = np.array([q["a"] for q in tr]); mu, sd = X.mean(0), X.std(0); sd[sd < 1e-9] = 1
    Z = (X - mu) / sd; st, qi = np.r_[0, np.cumsum(n)[:-1]], np.repeat(np.arange(len(tr)), n); b0 = B0 / T_ if prior else np.zeros(len(B0))
    def f(b):
        s = -Z @ b; e = np.exp(s - np.maximum.reduceat(s, st)[qi]); w = e / np.add.reduceat(e, st)[qi]; p = np.add.reduceat(w * y, st); r = p - a; k = .6; hub = np.where(np.abs(r) < k, r ** 2, 2 * k * np.abs(r) - k ** 2); dr = np.where(np.abs(r) < k, 2 * r, 2 * k * np.sign(r))
        return hub.mean() + l2 * ((b - b0) ** 2).sum(), (-(w * (y - p[qi]) * dr[qi]) @ Z) / len(tr) + 2 * l2 * (b - b0)
    bd = [((0, None) if B0[j] > 0 else (None, 0)) if signs else (None, None) for j in range(len(B0))]; b = minimize(f, b0.copy(), jac=True, method="L-BFGS-B", bounds=bd, options={"maxiter": 400}).x; return mu, sd, b

def logic_only(tr): X = np.concatenate([q["X"] for q in tr]); sd = X.std(0); sd[sd < 1e-9] = 1; return X.mean(0), sd, B0 / T

def choose(q, m, lo=5, hi=5, tau=None):
    """comps in order of score: always the best `lo`, then up to `hi` while a comp still earns at least `tau` of the best comp's weight"""
    s = -((q["X"] - m[0]) / m[1]) @ m[2]; o = np.argsort(-s, kind="stable"); w = np.exp(s[o] - s[o[0]]); k = min(lo, len(o))
    if tau is not None: k = int(np.clip((w >= tau).sum(), lo, hi))
    o, w = o[:k], w[:k]; return o, w / w.sum()

def value(q, m, **k): o, w = choose(q, m, **k); return float(w @ q["y"][o])
