"""Flagging a lot when the sales picked for it are far away: how the result moves with the share flagged (2026-12-16). Cutoffs in km are set on 2008 to 2012 and read on 2013 to 2015."""
from special_round import *
prep("_clean", 2008, D(2016, 1, 1)); V = versions("_clean")["new, one voice"]; S_ = details(V, range(2008, 2016), (1, 2, 3)); a = np.array(sorted(S_)); B = np.array([S_[k] for k in a]); w = 100 * np.abs(np.expm1(B[:, 0])); km = B[:, 3]; yr = np.searchsorted([D(v, 1, 1) for v in range(2004, 2030)], G["day"][a], side="right") + 2003; f, c = yr <= 2012, yr >= 2013; bo = A["boro"][G["i"][a]]; R = {}
print("all: 2008-12", round(np.median(w[f]), 1), "| 2013-15", round(np.median(w[c]), 1))
for q in (.05, .075, .1, .15, .2, .25):
    k = float(np.quantile(km[f], 1 - q)); out = []
    for nm, m in (("2008-12", f), ("2013-15", c)): x, y = w[m & (km > k)], w[m & (km <= k)]; out.append(f"{nm}: flags {len(x)/m.sum():.1%}, flagged miss {np.median(x):.0f}%, rest {np.median(y):.1f}%, big misses caught {100*(x>75).sum()/(w[m]>75).sum():.0f}%, p {mannwhitneyu(x, y).pvalue:.3f}"); R.setdefault(str(q), [k]).append([len(x) / m.sum(), float(np.median(x)), float(np.median(y)), float(mannwhitneyu(x, y).pvalue)])
    print(f"cutoff {q:.1%} = {k:.2f} km ({k*.621:.1f} mi) | " + " | ".join(out))
k = float(np.quantile(km[c], .85)); x, y = w[c & (km > k)], w[c & (km <= k)]; print(f"exactly 15% of 2013-15: over {k:.2f} km, flagged {np.median(x):.0f}%, rest {np.median(y):.1f}%, caught {100*(x>75).sum()/(w[c]>75).sum():.0f}%, p {mannwhitneyu(x,y).pvalue:.3f}", {b: round(100 * float(np.mean(km[c & (bo == b)] > k))) for b in np.unique(bo)})
json.dump(R, open(OUT_ / "far.json", "w"), indent=1)
