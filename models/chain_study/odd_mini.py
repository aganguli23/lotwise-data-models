import sys
from combo_c import *
import psycopg
NM = ["no filter", "nearest", "similar", "both"]; E = {}
for j in range(4):
    prep(f"_od{j}", 2008, D(2016, 1, 1)); s1 = versions("x")["new, one voice"]["s1"]; fast1(s1); e = np.mean([h[G["i"]] for h in step1(s1)], 0) - G["y"]; E[j] = {str(A["id"][i]): (e[k], int(G["day"][k])) for k, i in enumerate(G["i"])}
ok = set.intersection(*[set(E[j]) for j in (1, 2)]); ids = [i for i in ok if E[0][i][1] >= D(2007, 1, 1)]; b = np.abs([E[0][i][0] for i in ids]); print(len(ids), "ordinary sales, step 1 only")
for j in range(4): a = np.abs([E[j][i][0] for i in ids]); x = a - b; z = x[np.abs(x) > 1e-12]; s = np.array([E[j][i][0] for i in ids]); print(f"{NM[j]:10s} typical miss {100*np.median(np.abs(np.expm1(s))):.1f}%  error {100*a.mean():.2f} change {100*x.mean():+.2f} p {wilcoxon(z).pvalue if len(z) else 1:.4f}", flush=True)
for j in (1, 2): x = [E[0][i][0] for i in E[0] if i not in E[j] and E[0][i][1] >= D(2007, 1, 1)]; print(f"sales called odd by {NM[j]}: {len(x)}, typical miss {100*np.median(np.abs(np.expm1(x))):.0f}%")
