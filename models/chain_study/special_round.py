"""Special sites: patterns known BEFORE a sale that mark a lot our model cannot value normally (the user's idea, 2026-12-16). Such a lot is not given a normal value, the owner is sent to a professional.
The new model's misses on 2008 to 2015 sales. Written before any result was seen.
FIND      on 2008 to 2012: a pattern counts when its typical miss is at least 1.25 times that of the other sales, with p under 0.05 (rank test, Holm over all patterns) and at least 30 sales
CONFIRM   on 2013 to 2015, sales not used to find it: the typical miss is again at least 1.25 times that of the others, p under 0.05
USE       every confirmed pattern flags a site. Flagged sites may not be more than 10% of all sites. Accuracy is always reported for all sites and for the ones we value, with the share flagged
Saves err/factors/special.json"""
from combo_c import *
from scipy.stats import mannwhitneyu
def details(V, ys, seeds):
    """what is known about a site's value before the sale: spread of its picked sales, how unlike they are, how far, how old, how many were possible, how much the copies disagree"""
    H = step1(V["s1"]); E = [evid(H, V["s1"], V["s2"], s, ys, V["tag"]) for s in seeds]; P_, S_ = {}, {}
    for c in range(2):
        frames(H, c); X0, D0_ = F["X"], F["D"]; XX = topics(V["topics"], True, 2008)
        for v in ys:
            T, N_, _ = E[0][c, v]; q = np.mean([e[c, v][2].astype(float) for e in E], 0); F["X"] = XX; M = train(T, {"pair": q}, {**NEW_, "val": ("pair",)})
            for a in N_: P_.setdefault(a, []).append(scores_cfg(a, {"pair": q}, M))
        F["X"] = X0
    for a, p in P_.items():
        s, ad = (np.mean([x[j] for x in p], 0) for j in range(2)); o, w = weigh(s, None); r = F["st"][a] + o; v = F["y"][r] + ad[o]; one_ = [float(np.mean(F["y"][r] + x[1][o])) for x in p]; S_[a] = (float(v.mean()) - F["a"][a], v.std(), np.abs(F["D"][r, 0]).mean(), F["X"][r, 0].mean(), F["X"][r, 1].mean(), F["n"][a], abs(one_[0] - one_[1]), np.abs(H[0] - H[1])[G["i"][a]])
    return S_
def main():
    prep("_clean", 2008, D(2016, 1, 1)); V = versions("_clean")["new, one voice"]; S_ = details(V, range(2008, 2016), (1, 2, 3)); a = np.array(sorted(S_)); B = np.array([S_[k] for k in a]); i = G["i"][a]; e = np.abs(B[:, 0]); yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], G["day"][a], side="right") + 2003; f, c = yr <= 2012, yr >= 2013; hi = lambda x, q: x > np.nanquantile(x[f], q); lo = lambda x, q: x < np.nanquantile(x[f], q)
    bsf, land = np.exp(A["lbsf"][i]), np.exp(A["lland"][i]); P = {"picked sales disagree a lot (top 10%)": hi(B[:, 1], .9), "picked sales are very unlike the lot (top 10%)": hi(B[:, 2], .9), "picked sales are far away (top 10%)": hi(B[:, 3], .9), "picked sales are old (top 10%)": hi(B[:, 4], .9), "few possible sales (lowest 10%)": lo(B[:, 5], .1), "the two copies disagree (top 10%)": hi(B[:, 6], .9), "step 1's copies disagree (top 10%)": hi(B[:, 7], .9),
         "over 200,000 buildable SF": bsf > 2e5, "under 5,000 buildable SF": bsf < 5e3, "4 or more lots in the sale": A["lots"][i] >= 4, "manufacturing zoning": A["fam"][i] == "Manufacturing", "commercial zoning": A["fam"][i] == "Commercial", "mixed zoning": A["fam"][i] == "Mixed use (M/R)", "special district": A["special"][i] > 0, "split zoning": A["split"][i] > 0, "no city value": ~(A["fmv"][i] > 0),
         "city value per SF very low (lowest 10%)": lo(A["lav"][i], .1), "city value per SF very high (top 10%)": hi(A["lav"][i], .9), "building fills over 75% of the zoning": A["ratio"][i] > .75, "20 or more homes on the lot": A["units"][i] >= 20, "owner is public, a charity or a church": np.isin(A["owner"][i], ["public", "nonprofit"]), "Staten Island": A["boro"][i] == "Staten Island", "Bronx": A["boro"][i] == "Bronx", "Manhattan": A["boro"][i] == "Manhattan", "hotel, office or institution": np.isin(A["cls"][i], ["hotel", "office", "institution"]), "vacant lot": A["cls"][i] == "vacant", "frontage under 25 ft": A["front"][i] < 25}
    ids = A["id"][i]; import psycopg
    with psycopg.connect("dbname=lotwise") as cx: old = {r[0] for r in cx.execute("SELECT sale_id FROM dev_sites_03")}
    P["city records disagree on lot size"] = np.array([str(k) not in old for k in ids]); med = lambda m: 100 * float(np.median(np.expm1(e[m]))) if m.any() else np.nan
    def t(p, w): x, y = w & p, w & ~p; return [int(x.sum()), med(x), med(x) / med(y), float(mannwhitneyu(e[x], e[y]).pvalue) if x.sum() > 5 else 1.]
    R = {k: t(p, f) for k, p in P.items()}; o = sorted(R, key=lambda k: R[k][3]); mx = 0; good = []
    for n, k in enumerate(o):
        mx = max(mx, min(1, R[k][3] * (len(o) - n))); r2 = t(P[k], c); found = R[k][0] >= 30 and R[k][2] >= 1.25 and mx < .05; conf = found and r2[2] >= 1.25 and r2[3] < .05; conf and good.append(k); R[k] = [*R[k], mx, *r2, bool(found), bool(conf)]; print(f"{k:46s} 2008-12: n {R[k][0]:4d} miss {R[k][1]:.0f}% ratio {R[k][2]:.2f} p {mx:.3f} | 2013-15: n {r2[0]:4d} miss {r2[1]:.0f}% ratio {r2[2]:.2f} p {r2[3]:.3f} {'CONFIRMED' if conf else 'found' if found else ''}", flush=True)
    if good: g = np.any([P[k] for k in good], 0); print("flagged", f"{g.mean():.1%}", "typical miss, 2013 to 2015: all", round(med(c), 1), "valued", round(med(c & ~g), 1), "flagged", round(med(c & g), 1))
    json.dump(dict(patterns=R, confirmed=good), open(OUT_ / "special.json", "w"), indent=1)
if __name__ == "__main__": main()
