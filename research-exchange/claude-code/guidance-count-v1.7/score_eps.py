"""EPS reading check of COUNT_v1.7, written before any release was opened. Usage: score_eps.py labels.json WORK. Same strictness as the pilot's score.py:
found = a labelled release for which the reader has any valid full-year EPS guidance amount; exact = its set of (year, low, high) equals the labelled set. Basis is reported, not gated."""
import sys,json
from decimal import Decimal as Dc
from validate import check
from count import year
def model(a,p):
    out=set()
    for i in check(a,p)[0] if a else []:
        if i["metric"]!="eps" or i["period_type"]!="full_year" or i["source_of_number"]!="company_guidance" or i["form"] not in("range","point","at_least","up_to") or i["unit"]=="percent": continue
        v=lambda x:None if x is None else Dc(str(x)).normalize(); lo,hi=v(i["low"]),v(i["high"])
        if i["form"]=="at_least": lo,hi=(lo if lo is not None else hi),None
        elif i["form"]=="up_to": lo,hi=None,(hi if hi is not None else lo)
        elif i["form"]=="point": lo=hi=(lo if lo is not None else hi)
        if (lo,hi)!=(None,None): out.add((year(i["fiscal_year_label"]),lo,hi,i["basis"]))
    return out
def lab(l):
    v=lambda x:None if x is None else Dc(str(x)).normalize(); return {(e["fiscal_year"],v(e["low"]),v(e["high"]),e["basis"]) for e in l["entries"]}
n3=lambda s:{x[:3] for x in s}
if __name__=="__main__":
    L=json.load(open(sys.argv[1])); W=sys.argv[2]; P=json.load(open(W+"/count17/passages.json")); A={json.loads(l)["id"]:json.loads(l) for l in open(W+"/count17/read.jsonl")}
    M={k:model(A[k]["answer"],P[k]["passage"]) for k in L}; pos=[k for k in L if L[k]["entries"]]; neg=[k for k in L if not L[k]["entries"]]; f=[k for k in pos if M[k]]; x=[k for k in f if n3(M[k])==n3(lab(L[k]))]
    ok=len(f)>=.9*len(pos) and len(x)>=.95*len(f); print("found",len(f),len(pos),"exact",len(x),len(f),"basis also",sum(M[k]==lab(L[k]) for k in x),"invented",sum(bool(M[k]) for k in neg),len(neg),"PASS" if ok else "MISS: STOP")
    for k in set(L)-set(x)-{k for k in neg if not M[k]}: print(k,"LABEL",lab(L[k]),"MODEL",M[k])
