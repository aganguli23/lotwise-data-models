import json, sys, numpy as np
from datetime import date
from scipy import stats
import fast_calibrate as FC, train_simple_picker as T
S=sys.argv[1]; cut=(date(2024,12,13)-date(2000,1,1)).days
A=FC.load(); m=json.loads((T.MODEL_STORE/"simple_picker.json").read_text())
old=tuple(np.array(m[k]) for k in("beta","pair_mean","pair_std"))
g=T.build_queries(A,A["cluster"].copy(),m["cluster_order"],8); f=T.build_queries(A,A["cluster"].copy(),None,8)
bf=T.fit_beta([q for q in f if q["day"]<cut]); sid=A["sale_id"]
E={}
for n,qs,b in(("simple_kmeans",g,old),("simple_nokmeans",f,bf)):
    t=[q for q in qs if q["day"]>=cut]; E[n]={str(sid[q["i"]]):e for q,e in zip(t,T.topk_errors(t,*b))}
boro={}
for n in("live","hand"):
    E["final" if n=="live" else "hand"]={p["sale_id"]:abs(np.log(p["pred"]/p["actual"])) for p in json.load(open(f"{S}/f_{n}.json"))["preds"] if p["ok"]}
for p in json.load(open(f"{S}/f_live.json"))["preds"]: boro[p["sale_id"]]=p["borough"]
pct=lambda e:100*np.expm1(np.median(e)); rng=np.random.default_rng(7)
def table(ids,names):
    for nm,keep in(("All",None),("MN+BK",("Manhattan","Brooklyn")),("Manhattan",("Manhattan",)),("Brooklyn",("Brooklyn",)),("Queens",("Queens",)),("Bronx",("Bronx",)),("Staten Island",("Staten Island",))):
        s=[i for i in ids if keep is None or boro[i] in keep]; V={n:np.array([E[n][i] for i in s]) for n in names}
        print(f"{nm:14s} n={len(s):4d} "+" | ".join(f"{n} {pct(v):.1f}% w25 {100*(np.expm1(v)<=.25).mean():.0f}%" for n,v in V.items()))
        for o in names[1:]:
            x,y=V["final"],V[o]; b=[np.median(x[k])-np.median(y[k]) for k in(rng.integers(0,len(x),len(x)) for _ in range(4000))]
            print(f"      final vs {o}: p {stats.wilcoxon(x,y).pvalue:.3g}, CI [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}], final closer {100*(x<y).mean():.0f}%")
c=sorted(set.intersection(*[set(v) for v in E.values()])); print("== sales all four value"); table(c,["final","simple_nokmeans","simple_kmeans","hand"])
c=sorted(set(E["final"])&set(E["simple_nokmeans"])); print("== all sales, final vs no k-means"); table(c,["final","simple_nokmeans"])
