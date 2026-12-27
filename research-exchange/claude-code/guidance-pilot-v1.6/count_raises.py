"""Free recount from answers already on disk: no model call, no price. Usage: count_raises.py WORK. Definitions fixed before running:
A revenue amount, from the LABELS. B revenue growth rate only, from the model. C EPS, from the model. D any of them, one event per release.
Pair = same company, fiscal year and basis (unstated matches only unstated), against the latest earlier release in the 300 within 200 days that gave it.
Raise = midpoint up >= 1%. Growth is compared as the revenue level it implies, (1+new)/(1+old)-1. EPS needs an earlier midpoint above zero.
strict = item passes validate.py. loose = also accepts growth rates written in words when the quote is really in the passage, and a missing year read as the release's year (rough)."""
import sys,json,collections,datetime as dt
from scipy.stats import chi2
from score import year
from validate import check,N
W=sys.argv[1]; EXPO=60794
R=[x for x in json.load(open(W+"/pilot_releases.json")) if x["set"]=="pilot"]; L=json.load(open(W+"/pilot16/labels.json")); M={json.loads(l)["id"]:json.loads(l)["answer"] for l in open(W+"/pilot16/main.jsonl")}
mid=lambda a,b:(a+b)/2 if a is not None and b is not None else None
def items(x,loose):
    a=x["acc"]; o={}
    for e in L.get(a,{}).get("entries",[]):
        m=mid(e["low"],e["high"])
        if m and e["currency"]=="USD": o[("A",e["fiscal_year"],e["basis"])]=m
    if a in M:
        k,b=check(M[a],x["passage"])
        if loose: k=k+[i for i in b if i["why"]=="number not in quote" and i["form"]=="growth_only"]
        for i in k:
            if i["period_type"]!="full_year" or i["source_of_number"]!="company_guidance": continue
            y=year(i["fiscal_year_label"]) or (int(x["time"][:4]) if loose else None); m=mid(i["low"],i["high"])
            if y is None or m is None: continue
            if i["metric"]=="revenue" and i["form"]=="growth_only" and i["unit"]=="percent": o[("B",y,i["basis"])]=1+m/100
            if i["metric"]=="eps" and i["form"] in("range","point") and i["unit"]=="units": o[("C",y,i["basis"])]=m
    return o
def run(loose,cut=.01):
    co=collections.defaultdict(list); has=collections.defaultdict(set); pr=collections.defaultdict(set); up=collections.defaultdict(set); dn=collections.defaultdict(set); ev=[]
    for x in R: co[x["cik"]].append(x)
    for c,v in co.items():
        prev={}
        for x in sorted(v,key=lambda x:x["time"]):
            t=dt.date.fromisoformat(x["time"][:10]); o=items(x,loose)
            for k,m in o.items():
                has[k[0]].add(x["acc"])
                if k in prev and (t-prev[k][0]).days<=200 and prev[k][1]>0:
                    ch=m/prev[k][1]-1; pr[k[0]].add(x["acc"]); ev.append((k[0],c,x["name"],str(t),k[1],k[2],round(100*ch,2)))
                    if ch>=cut-1e-12: up[k[0]].add(x["acc"])
                    if ch<=-cut+1e-12: dn[k[0]].add(x["acc"])
            prev.update({k:(t,m) for k,m in o.items()})
    for d in(has,pr,up,dn): d["D"]=set().union(*[d[z] for z in "ABC"])
    cik={x["acc"]:x["cik"] for x in R}; q={x["acc"]:(int(x["time"][5:7])-1)//3+1 for x in R}
    print("\n","loose" if loose else "strict",f"raise >= {cut:.1%}"); print("def releases companies pairs raises raise_companies cuts projected(300) projected(225) upper95(225) by_quarter")
    for z in "ABCD":
        n=len(up[z]); print(z,len(has[z]),len({cik[a] for a in has[z]}),len(pr[z]),n,len({cik[a] for a in up[z]}),len(dn[z]),round(n/300*EXPO),round(n/225*EXPO),round(chi2.ppf(.975,2*n+2)/2/225*EXPO),[sum(q[a]==i for a in up[z]) for i in(1,2,3,4)])
    print("raises also holding a cut in another measure or basis",len(up["D"]&dn["D"])); return ev
e=run(False); run(True); run(False,.001)
print(); [print(*x) for x in sorted(e) if x[0]!="A" and abs(x[-1])>=1]
import random
print("\nEPS sensitivity (strict, 1%): raises, companies, projected(300), 95% range from resampling whole companies")
C=sorted({x["cik"] for x in R}); nm={x["acc"]:x["cik"] for x in R}; key={(x["cik"],x["time"][:10]):x["acc"] for x in R}
E=[(key[(c,t)],c,b,ch) for z,c,_,t,_,b,ch in e if z=="C"]
for lab_,f in(("any basis",lambda b:True),("not GAAP-labelled",lambda b:b!="gaap"),("GAAP-labelled",lambda b:b=="gaap")):
    for clean in(False,True):
        u={a:c for a,c,b,ch in E if f(b) and ch>=1}; u={a:c for a,c in u.items() if not(clean and any(a==a2 and ch<=-1 for a2,_,_,ch in E))}
        n=collections.Counter(u.values()); g=random.Random(1); bs=sorted(sum(n[g.choice(C)] for _ in C) for _ in range(20000)); print(lab_,"| no basis cut" if clean else "|",len(u),len(n),round(len(u)/300*EXPO),[round(bs[i]/300*EXPO) for i in(500,19499)],"share of draws >=3000: %.0f%%"%(100*sum(b/300*EXPO>=3000 for b in bs)/20000))
if len(sys.argv)>2:
    for a in sorted({a for a,_,_,ch in E if ch>=1},key=lambda a:(nm[a],a)):
        v=[x for x in sorted(R,key=lambda x:x["time"]) if x["cik"]==nm[a]]; i=[x["acc"] for x in v].index(a); print("\n##",v[i]["name"],v[i]["time"][:10])
        for x in v[max(0,i-1):i+1]:
            for k in check(M[x["acc"]],x["passage"])[0] if x["acc"] in M else []:
                if k["metric"]=="eps": print("  ",x["time"][:10],k["fiscal_year_label"],k["basis"],k["low"],k["high"],"|",k["quote"][:190])
