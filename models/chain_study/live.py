"""Errors of the version that is live (models/areas with the two fixes), same sites and clock, for comparison."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "areas"))
from rounds import *
def main():
    y = list(PRE) + list(TEST); setup(y); X = np.concatenate([q["X"][:, :21] for q in W["Q"][::5]]); W["ms"] = {n: (X[:, j].mean(), X[:, j].std()) for j, n in enumerate(GAPS[:21])}; O = {r: {**BASE, "odd": ODD, "temp": FLAT} for r in range(3)}
    with mp.get_context("fork").Pool(12) as p: need([(v, r, O[r], False) for v in y for r in range(3)], p)
    e = errors((O, []), y); np.save(K.CACHE / "err" / "live_err.npy", e); d = W["day"]
    for n, a, b in (("2016 to 2018", D(2016, 1, 1), MID), ("2019 to 2020", MID, CUT)): m = (d >= a) & (d < b); print(f"LIVE {n}: {g_(e[m]):.1f}% {np.nanmean(np.abs(e[m])):.4f}")
if __name__ == "__main__": main()
