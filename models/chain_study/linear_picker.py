"""A simple baseline for the backtest (2026-12-16): one linear regression picks 8 comps, and their prices are averaged with no adjustment.
One row per (lot, possible comp). Xs: the 20 plain gaps between the two (distance, age, size, frontage, density, zoning, subway, what stands there and so on), nothing from layers 1 or 2. Y: how far the comp's price was from the lot's
(absolute log gap). Ordinary least squares, every lot counts the same. Refitted each January on the last 10.5 years of sales known by then, the same clock, pools and 2,863 test sales as Lotwise.
Run from models/chain_study with PYTHONPATH=.:../chain:../areas:../refine:../../api. Saves err/factors/linear_picker.json"""
import combo_c as CC
from combo2 import *
def main():
    prep("_od0~_od2", 2016, D(2025, 1, 1)); V = CC.versions("_od0~_od2")["installed"]; capped(V["cap"]); frames(step1(V["s1"]), 1); use = [k for k, g in enumerate(GAPS) if g not in ("profile_gap", "fundamentals_gap")]; print(len(use), [GAPS[k] for k in use])
    X = np.nan_to_num(F["X"][:, use]); e = np.abs(F["y"] - F["a"][F["s"]]); H = pickle.load(open(K.CACHE / "err" / "handover_03.pkl", "rb")); O = H["out"]; w = O[:, 6] - O[:, 0]; same = {str(i) for i, y, q in zip(H["ids"], H["yr"], w) if 2016 <= y <= 2024 and np.isfinite(q)}; out = {}
    for v in range(2016, 2025):
        T = np.zeros(len(F["n"]), bool); T[learn_ids(v)] = True; r = np.nonzero(T[F["s"]])[0]; mu, sd = X[r].mean(0), X[r].std(0) + 1e-9; W = np.sqrt(1 / F["n"][F["s"][r]]); Z = np.column_stack([np.ones(len(r)), (X[r] - mu) / sd]); b = np.linalg.lstsq(Z * W[:, None], e[r] * W, rcond=None)[0]
        N_ = np.nonzero((F["day"] >= D(v, 1, 1)) & (F["day"] < D(v + 1, 1, 1)) & (F["n"] >= 4))[0]
        for a in N_: s = slice(F["st"][a], F["st"][a] + F["n"][a]); p = (X[s] - mu) / sd @ b[1:]; out[str(A["id"][G["i"][a]])] = float(F["y"][s][np.argsort(p, kind="stable")[:8]].mean() - F["a"][a])
        print(v, T.sum(), "lots learned from,", len(N_), "valued")
    x = 100 * np.abs(np.expm1([out[i] for i in sorted(same) if i in out])); R = {"n": len(x), "miss": float(np.median(x)), "within25": float(100 * (x < 25).mean())}; print(R); json.dump(R, open(OUT_ / "linear_picker.json", "w"), indent=1)
def learn_ids(v): CH.WINDOW = 10.5; return np.nonzero(CH.learn(v, F["day"], F["known"]) & (F["n"] >= 4))[0]
if __name__ == "__main__": main()
