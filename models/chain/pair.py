"""Trained weighted average of two window lengths (no gap): pair.py 3 10. The weight for year v minimises the error of the up to 7 years of sales before it, known 90 days before that January."""
from collar import *
import sys
S_, L_ = (int(x) for x in sys.argv[1:3])
def main():
    Q, i, day, known, ar = sites(2010, 10 ** 9); Z = pickle.load(open(K.CACHE / "err" / "windows.pkl", "rb")); assert (Z["day"] == day).all(); yr = Z["yr"]; E = {w: Z["R"][w, 0, 1][0] for w in WIN}; a4, a7, seven = E[S_], E[L_], E[7]; WG = np.linspace(0, 1, 21); hub = lambda a: np.where(a < .6, a ** 2, 1.2 * a - .36); H = np.column_stack([hub(np.abs(w * a4 + (1 - w) * a7)) for w in WG])
    R = {"7 years": seven, f"{S_} years": a4, f"{L_} years": a7, "half and half": (a4 + a7) / 2, "5 model average": sum(E.values()) / 5}; L = {}
    for n, by in (("TRAINED", 0), ("trained, by area", 1)):
        o = np.full(len(yr), np.nan); L[n] = {}
        for v in range(2017, NOW + 1):
            T = (yr >= max(2016, v - 7)) & (yr < v) & (known < D(v, 1, 1) - LEAD) & np.isfinite(a4 + a7)
            for a in (range(3) if by else [None]): k = T & (ar == a) if by else T; s = (H[k].sum(0) + 300 * H[T].mean(0)) / (k.sum() + 300); w = WG[int(s.argmin())]; m = (yr == v) & ((ar == a) if by else True); o[m] = (w * a4 + (1 - w) * a7)[m]; L[n].setdefault(v, []).append(round(float(w), 2))
        R[n] = o
    P = [("2017-26", yr >= 2017), ("2019-21", (yr >= 2019) & (yr <= 2021)), ("TEST 21-24", (yr >= 2021) & (yr <= 2024)), ("2025-26", yr >= 2025), ("Manhattan", (yr >= 2017) & (ar == 0))]; p = lambda x, z, m: (lambda d: wilcoxon(d).pvalue if len(d) > 20 else 1)((lambda d: d[np.isfinite(d) & (np.abs(d) > 1e-12)])(np.abs(x[m]) - np.abs(z[m]))); print(" " * 20 + "".join(f"{n:>25s}" for n, _ in P) + "   p vs 5 model average")
    for n, e in R.items(): print(f"{n:20s}" + "".join(f"{g_(e[m]):8.1f}% {mae(e[m]):.4f} (p{p(e, seven, m):.3f})" for _, m in P) + f"   {p(e, R['5 model average'], yr >= 2017):.3f}")
    print("weight on the shorter model:", L); print("hindsight, error by weight on the shorter:", {round(float(w), 2): round(mae((w * a4 + (1 - w) * a7)[yr >= 2017]), 4) for w in WG[::2]}); tr = R["TRAINED"]; d = np.abs(a4 - a7); k = yr >= 2017; q = np.nanquantile(d[k], [1/3, 2/3]); print("error correlation", np.corrcoef(a4[k], a7[k])[0, 1].round(3), "miss when the two agree, middle, disagree", [round(g_(tr[k & (d >= l) & (d < h)]), 1) for l, h in ((0, q[0]), (q[0], q[1]), (q[1], 9))], "trained against half and half p", round(p(tr, R["half and half"], k), 2)); print("by year", {v: [round(g_(R[n][yr == v]), 1) for n in ("7 years", "TRAINED", "5 model average")] for v in range(2017, NOW + 1)})
if __name__ == "__main__": main()
