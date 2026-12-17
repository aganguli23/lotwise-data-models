"""Are the 28 profile numbers skewed by overlapping facts? (the user's question, 2026-12-16.) 246 facts go in, and 201 of them are yes or no labels for zoning and districts, so those topics could speak louder than
they should. Each version is rebuilt and the whole chain retrained on 2003 to 2015 sales, judged on 2008 to 2015, without value as a building. Written before any result was seen.
  today      28 numbers from all 246 facts, each fact counts the same
  no copies  of every pair of facts that move together by more than 0.9, one is left out first
  balanced   every topic (position, density, size, zoning labels, districts, nearby places, other) gets the same total say, however many facts describe it
  first 11   only the first 11 of today's numbers, the ones with a clear meaning
  none       no profile at all
RULE (the user asked on 2026-12-16 to clean up step 1, set before this round ran): the version with the lowest step 1 error replaces today's if that error is lower with p under 0.05 and the final value is not
significantly worse (added miss above 0 with p under 0.05). Step 4's own profile gap is decided in gap_round.py. Saves err/factors/profile.json"""
import factors as FA
from factors import *
def grp(n):
    for k, f in (("district", n.startswith(("cd=", "council=", "boro="))), ("position", n.startswith(("km_", "lat", "lon", "xcoord", "ycoord"))), ("near", n.startswith("pt_")), ("zoning", n.startswith(("zone=", "family=", "overlay=", "special=", "has_", "split", "n_zon", "transitzone"))), ("density", "far" in n), ("size", n.startswith(("lot", "front", "irr")) or n == "log_lot_area")):
        if f: return k
    return "other"
MODE = ""; load0 = K.load
def load(*a):
    r = load0(*a); Z, c, t = A["Z"], A["Zcols"], A["Zfit"]; s = np.ones(len(c))
    if MODE == "no copies":
        C = np.corrcoef(Z[t].T)
        for j in range(len(c)):
            if any(s[i] and abs(C[i, j]) > .9 for i in range(j)): s[j] = 0
    if MODE == "balanced": g = np.array([grp(x) for x in c]); s = np.array([1 / np.sqrt((g == x).sum()) for x in g]) * np.sqrt(len(c) / len(set(g)))
    if MODE in ("no copies", "balanced"): _, _, vt = np.linalg.svd(Z[t] * s, full_matrices=False); A["pc"] = (Z * s) @ vt[:40].T
    if MODE == "first 11": A["pc"][:, 11:] = 0
    if MODE == "none": A["pc"][:] = 0
    return r
K.load = load
def one(m):
    global MODE
    MODE = m; FA.OUT_ = OUT_ / ("profile_" + m.replace(" ", "_")); FA.OUT_.mkdir(exist_ok=True); setup(2008, D(2016, 1, 1)); H = step1(BASE1 - {9}); e, z = chain_s(H, range(2008, 2016), FULL2 - {3, 18 + T4["asis_gap"][0]}, FULL4 - set(T4["asis_gap"])); return m, np.mean([h[G["i"]] for h in H], 0) - G["y"], e, z
def main():
    E = {}
    from concurrent.futures import ProcessPoolExecutor
    setup(2008, D(2016, 1, 1))
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as p:
        for m, *r in p.map(one, ("today", "no copies", "balanced", "first 11", "none")): E[m] = r; print("done", m, flush=True)
    R = {}
    for m, r in E.items():
        R[m] = {}
        for k, n in ((0, "step 1"), (1, "final")):
            a, b = np.abs(r[k]), np.abs(E["today"][k]); t = np.isfinite(a) & np.isfinite(b) & (G["day"] >= D(2008, 1, 1)); x = (a - b)[t]; bt = 100 * x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); z = x[np.abs(x) > 1e-12]; R[m][n] = [100 * float(a[t].mean()), 100 * float(x.mean()), *map(float, np.quantile(bt, [.025, .975])), float(wilcoxon(z).pvalue) if len(z) else 1., 100 * float(np.median(np.expm1(a[t])))]
        print(f"{m:10s}", {k: [round(q, 3) for q in v] for k, v in R[m].items()}, flush=True)
    json.dump(R, open(OUT_ / "profile.json", "w"), indent=1)
if __name__ == "__main__": main()
