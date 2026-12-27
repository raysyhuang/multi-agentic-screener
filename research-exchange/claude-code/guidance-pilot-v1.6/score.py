"""Five pilot checks (PILOT_v1.6). Written before any label or pilot answer was seen. Usage: score.py labels.json passages.json main.jsonl repeat.jsonl
Fixed choices: an item counts only if it is company full-year revenue guidance with an amount and passes validate.py. "Exactly right" = the set of
(year, low, high) equals the labelled set, nothing missing and nothing extra; basis is reported, not gated. Guidance only in another currency is left out of
found and invented, and counted. A call without a valid answer counts as not found. "Class" for one release alone = that same set plus basis, stricter than RAISE/HOLD/CUT."""
import sys,json,re
from decimal import Decimal as Dc
from validate import check
SC={"units":1,"thousands":10**3,"millions":10**6,"billions":10**9}
def year(s):
    m=re.findall(r"(?:19|20)\d\d",s or ""); 
    if m: return int(m[-1])
    m=re.findall(r"(?<!\d)'?(\d\d)(?!\d)",s or ""); return 2000+int(m[-1]) if m else None
def model(a,p):
    out=set()
    for i in check(a,p)[0]:
        if i["metric"]!="revenue" or i["period_type"]!="full_year" or i["source_of_number"]!="company_guidance" or i["form"] not in("range","point","at_least","up_to") or i["unit"] not in SC: continue
        v=lambda x:None if x is None else int(Dc(str(x))*SC[i["unit"]])
        lo,hi=v(i["low"]),v(i["high"])
        if i["form"]=="at_least": lo,hi=(lo if lo is not None else hi),None
        elif i["form"]=="up_to": lo,hi=None,(hi if hi is not None else lo)
        elif i["form"]=="point": lo=hi=(lo if lo is not None else hi)
        if (lo,hi)!=(None,None): out.add((year(i["fiscal_year_label"]),lo,hi,i["basis"],(i["currency"] or "USD").upper().replace("US$","USD").replace("$","USD")))
    return out
n3=lambda s:{x[:3] for x in s}
def lab(l):
    r=lambda x:None if x is None else int(round(Dc(str(x))))
    return {(e["fiscal_year"],r(e["low"]),r(e["high"]),e["basis"],e["currency"].upper()) for e in l["entries"]}
if __name__=="__main__":
    L,P,M,R=[json.load(open(f)) if f.endswith(".json") else {json.loads(x)["id"]:json.loads(x) for x in open(f)} for f in sys.argv[1:5]]
    P={x["id"]:x["passage"] for x in P}; A={k:model(v["answer"],P[k]) if v["status"]=="ok" else None for k,v in M.items()}; B={k:model(v["answer"],P[k]) if v["status"]=="ok" else None for k,v in R.items()}
    assert set(M)==set(P) and set(L)<=set(P)
    usd={k for k,l in L.items() if any(x[4]=="USD" for x in lab(l))}; other={k for k,l in L.items() if l["entries"]}-usd; none=set(L)-usd-other
    found={k for k in usd if A[k]}; exact={k for k in found if n3(A[k])==n3(lab(L[k]))}; inv={k for k in none if A[k]}
    diff=[k for k in B if A[k]!=B[k]]; bad=[k for k,v in M.items() if v["status"]!="ok"]+[k for k,v in R.items() if v["status"]!="ok"]
    T=[("found",len(found),len(usd),">=0.90",len(found)>=.9*len(usd)),("exact",len(exact),len(found),">=0.95",len(exact)>=.95*len(found)),("invented",len(inv),len(none),"<=0.05",len(inv)<=.05*len(none)),
       ("repeat differs",len(diff),len(B),"<=2 of 50",len(diff)<=2 and len(B)==50),("no valid answer or tool",len(bad),len(M)+len(R),"<=0.01",len(bad)<=.01*(len(M)+len(R)))]
    for t in T: print(*t[:4],"PASS" if t[4] else "MISS")
    print("labelled",len(L),"other currency",len(other),"basis also equal",sum(A[k]==lab(L[k]) for k in exact)); print("RESULT","PASS" if all(t[4] for t in T) else "FAIL")
    print("missed",sorted(usd-found)); print("not exact",sorted(found-exact)); print("invented",sorted(inv)); print("differs",diff); print("bad",bad)
