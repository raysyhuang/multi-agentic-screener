"""COUNT_v1.8 rule. Usage: count.py plan|count WORK. WORK = the local work folder; answers in WORK/count18, passages shared with v1.7.
plan  = fetch what is needed next and write WORK/count18/next.json (targets first, then earlier 2.02 releases newest first, then in-between 7.01/8.01 for apparent raises)
count = print the result; refuses while any needed release is unread or more than 2% of the reads are bad. Fixed here, as in v1.7 unless marked:
- The earlier guidance is the latest earlier release (<=200 days) that gives a usable EPS figure for that fiscal year. If no basis matches in it, there is no pair; older ones are not searched.
- Usable = valid EPS item, range or point, dollars or no currency named, a known year. NEW: two different figures for one year and basis make that year and basis unusable.
- NEW: for property trusts (SEC code 6798) only adjusted pairs count. The basis is still chosen first, by the fixed order.
- A release is one event if any fiscal year in it is raised."""
import sys,os,json,csv,datetime as dt,re
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+"/../guidance-stage0-20261227"]
from validate import clean,usd
from decimal import Decimal as Dc
def eps(a,p):
    o={}
    for i in clean(a,p)[0] if a else []:
        if i["measure"]=="eps" and i["form"] in("range","point") and usd(i["currency"]) and i["fiscal_year"] and i["basis"] in("adjusted","unlabelled","gaap"):
            o.setdefault(i["fiscal_year"],{}).setdefault(i["basis"],{}).setdefault((i["low"],i["high"]),i)
    u={y:{b:((k[0]+k[1])/2,i) for b,z in v.items() if len(z)==1 for k,i in z.items()} for y,v in o.items()}
    return {y:v for y,v in u.items() if v}
def pair(new,old):
    for b in("adjusted","unlabelled","gaap"):
        if b in new and b in old: return b,old[b][0],new[b][0],new[b][1],old[b][1]
def days(a,b): return (dt.date.fromisoformat(a)-dt.date.fromisoformat(b)).days
class S:
    def __init__(s,W):
        s.W=W; s.F=json.load(open(W+"/sec_filings.json")); s.T=list(csv.DictReader(open(H+"/../guidance-count-v1.7/sample_600.csv"))); p=W+"/count17/passages.json"; s.P=json.load(open(p)) if os.path.exists(p) else {}
        p=[W+"/count18/gate.jsonl",W+"/count18/rest.jsonl"]; s.A={json.loads(l)["id"]:json.loads(l) for q in p if os.path.exists(q) for l in open(q)}
    def known(s,a): return a in s.P and (not s.P[a]["passage"] or a in s.A)
    def g(s,a): return eps(s.A[a]["answer"],s.P[a]["passage"]) if a in s.A else {}
    def earlier(s,t,items):
        R=sorted({(x[4],x[0],x[3]) for x in s.F[t["cik"]][3] if x[1]=="8-K" and set(x[2].split(","))&items},reverse=True); me=next(x[4] for x in s.F[t["cik"]][3] if x[3]==t["accession"])
        return [(a,d) for z,d,a in R if z<me and a!=t["accession"] and days(t["filed"],d)<=200]
    def judge(s,t):
        """-> (missing accessions, events) for one target"""
        if not s.known(t["accession"]): return [t["accession"]],[]
        miss=[]; ev=[]; new=s.g(t["accession"])
        for y,n in new.items():
            for wide in(False,True):
                pr=None
                for a,d in s.earlier(t,{"2.02","7.01","8.01"} if wide else {"2.02"}):
                    if not s.known(a): miss.append(a); pr=None; break
                    if y in s.g(a): pr=(a,d,s.g(a)[y]); break
                e=None
                if pr:
                    p=pair(n,pr[2])
                    if p:
                        b,o,m,i,j=p; ch=m/o-1 if o>=Dc("0.20") else None
                        r="prior below $0.20" if ch is None else "trust, not adjusted" if b!="adjusted" and t["sic"]=="6798" else "deal" if i["attributed_to_deal"] else "raise" if ch>=Dc("0.01") else "not up 1%"
                        e=dict(n=int(t["n"]),company=t["company"],filed=t["filed"],acc=t["accession"],prior_acc=pr[0],prior_filed=pr[1],year=y,basis=b,change_exact=None if ch is None else str(ch),old=str(o),new=str(m),change_pct=None if ch is None else round(float(ch*100),2),verdict=r,quote=i["quote"],prior_quote=j["quote"])
                if not e or e["verdict"]!="raise" or miss: break      # only an apparent raise needs the in-between releases
            if e: ev.append(e)
            elif not miss: ev.append(dict(n=int(t["n"]),acc=t["accession"],year=y,verdict="no pair"))
        return miss,ev
if __name__=="__main__":
    cmd,W=sys.argv[1:3]; s=S(W); J=[s.judge(t) for t in s.T]; miss=list(dict.fromkeys(a for m,_ in J for a in m))
    if cmd=="plan":
        from concurrent.futures import ThreadPoolExecutor
        from filings import exhibits,passages
        cik={x[3]:c for c in {t["cik"] for t in s.T} for x in s.F[c][3]}
        def go(a):
            for k in range(2):
                try: X=exhibits(cik[a],a,W+"/sec/ex"); break
                except Exception as e:
                    if k: return a,dict(passage="",error=str(e)[:120])
            Q=[passages(x) for _,x in X]; return a,dict(passage="\n=== next exhibit ===\n".join(p for p,_ in Q if p),cut=any(z for _,z in Q),n_ex=len(X))
        need=[a for a in miss if a not in s.P]
        with ThreadPoolExecutor(6) as ex:
            for a,r in ex.map(go,need): s.P[a]=r
        json.dump(s.P,open(W+"/count17/passages.json","w")); q=[dict(id=a,passage=s.P[a]["passage"]) for a in miss if s.P[a]["passage"] and a not in s.A]
        json.dump(q,open(W+"/count18/next.json","w")); print("needed",len(miss),"fetched",len(need),"errors",sum("error" in s.P[a] for a in need),"no exhibit",sum(s.P[a].get("n_ex")==0 for a in need),"to read",len(q))
    else:
        if miss: raise SystemExit(f"REFUSED: {len(miss)} needed releases are unread")
        b=[a for a,v in s.A.items() if v["status"]!="ok"]; print("reads",len(s.A),"bad",len(b),b)
        if len(b)>.02*len(s.A): raise SystemExit("NO COUNT: more than 2% bad reads, close as could not be measured")
        E=[e for _,ev in J for e in ev]; import collections
        print("targets with a passage",sum(bool(s.P.get(t["accession"],{}).get("passage")) for t in s.T),"with usable EPS guidance",sum(bool(s.g(t["accession"])) for t in s.T)); print(collections.Counter(e["verdict"] for e in E))
        r=[e for e in E if e["verdict"]=="raise"]; json.dump(r,open(W+"/count18/raises.json","w"),indent=1)
        for x in(1,2,3): print(f">= {x}%",len({e["acc"] for e in r if Dc(e["change_exact"])>=Dc(x)/100}))
        print("over 40%, check for a split",[(e["n"],e["change_pct"]) for e in r if Dc(e["change_exact"])>Dc("0.40")])
