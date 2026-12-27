"""2016 only: 75 companies x 4 consecutive earnings releases (300) for the pilot, 12 other companies x 4 to tune the prompt."""
import sys,os,csv,json,random
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from filings import exhibits,passages
W=sys.argv[1]; F=json.load(open(W+"/sec_filings.json")); C=sorted({r["cik"] for r in csv.DictReader(open(W+"/link_check.csv")) if r["quarter"]=="2017Q1" and r["status"].startswith("name_ok")})
ok={}
for c in C:
    q={}
    for d,f,it,a,t in F[c][3]:
        if d[:4]=="2016" and f=="8-K" and "2.02" in it.split(","): q.setdefault((int(d[5:7])-1)//3,(a,t))
    if len(q)==4: ok[c]=[q[i] for i in range(4)]
s=random.Random(20161227).sample(sorted(ok),87); J=[(c,k,a,t,"pilot" if i<75 else "dev") for i,c in enumerate(s) for k,(a,t) in enumerate(ok[c])]
def go(j):
    c,k,a,t,g=j
    try: X=exhibits(c,a,W+"/sec/ex")
    except Exception as e: return dict(cik=c,q=k,acc=a,time=t,set=g,error=str(e)[:120])
    P=[passages(x) for _,x in X]; txt="\n=== next exhibit ===\n".join(p for p,_ in P if p)
    return dict(cik=c,q=k,acc=a,time=t,set=g,name=F[c][0],fye=F[c][2],n_ex=len(X),chars=sum(len(x) for _,x in X),passage=txt,cut=any(z for _,z in P))
with ThreadPoolExecutor(6) as ex: R=list(ex.map(go,J))
json.dump(R,open(W+"/pilot_releases.json","w"))
for g in("pilot","dev"):
    x=[r for r in R if r["set"]==g]; p=sorted(len(r.get("passage","")) for r in x if r.get("passage"))
    print(g,len(x),"errors",sum("error" in r for r in x),"no exhibit",sum(r.get("n_ex")==0 for r in x),"with passage",len(p),"median chars",p[len(p)//2],"p90",p[int(.9*len(p))],"cut",sum(bool(r.get("cut")) for r in x))
print([r["error"] for r in R if "error" in r][:5])
