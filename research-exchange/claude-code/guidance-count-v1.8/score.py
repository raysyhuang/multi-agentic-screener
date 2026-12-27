"""Gate of COUNT_v1.8 step 3. score.py labels.json passages.json answers.jsonl [show]. Labels use the reader's own schema, {accession:[items]}.
Judged = measure eps, dollars or no currency, basis adjusted / unlabelled / gaap. Exact = same set of (year, adjusted or not, low, high, form). A null year is right if the labels say null."""
import sys,json
from decimal import Decimal as Dc
from validate import clean,usd
def key(items,judged=True):
    o=set()
    for i in items:
        if i["measure"]!="eps" or not usd(i["currency"]) or (judged and i["basis"] not in("adjusted","unlabelled","gaap")): continue
        v=lambda x:None if x is None else Dc(str(x)).normalize()+0
        lo,hi=v(i["low"]),v(i["high"])
        if lo is not None and hi is not None and lo>hi: lo,hi=hi,lo
        o.add((i["fiscal_year"],i["basis"]=="adjusted",lo,hi,"point" if i["form"]=="range" and lo==hi else i["form"]) if judged else (i["fiscal_year"],lo,hi))
    return o
def main(L,P,A,show):
    G={k:key(v) for k,v in L.items()}; K={k:clean(A[k]["answer"],P[k]) for k in L}; M={k:key(K[k][0]) for k in L}
    pos=[k for k in G if G[k]]; neg=[k for k in G if not G[k]]; f=[k for k in pos if M[k]]; x=[k for k in f if M[k]==G[k]]; inv=[k for k in neg if M[k]]
    ok=[len(f)>=.9*len(pos),len(x)>=.95*len(f),len(inv)<=.05*len(neg)]
    for n,a,b,t,z in(("found",len(f),len(pos),">=90%",ok[0]),("exact",len(x),len(f),">=95%",ok[1]),("invented",len(inv),len(neg),"<=5%",ok[2])): print(n,a,"of",b,t,"PASS" if z else "MISS")
    print("GATE","PASS" if all(ok) else "MISS: STOP AND CLOSE"); fb=lambda s:{(i["fiscal_year"],i["basis"],i["low"] if i["low"] is None else Dc(str(i["low"]))) for i in s if i["measure"]=="eps" and i["basis"] in("gaap","unlabelled")}
    print("information only: v1.7-style (year, low, high) with every basis",sum(key(K[k][0],False)==key(L[k],False) for k in f),"of",len(f),"| gaap/unlabelled named differently",sum(fb(K[k][0])!=fb(L[k]) for k in x),"| bad reads",sum(A[k]["status"]!="ok" for k in L))
    if show:
        S=lambda s:sorted(map(str,((y,"adj" if a else "not",str(l),str(h),q) for y,a,l,h,q in s)))
        for k in L:
            if M[k]!=G[k]: print("\n#",k,A[k]["status"],"\n  LABEL",S(G[k]),[i["quote"][:140] for i in L[k] if i["measure"]=="eps"],"\n  MODEL",S(M[k]),[i["quote"][:140] for i in K[k][0] if i["measure"]=="eps"],"\n  REJ",[(i["why"],i["fiscal_year"],i["low"],i["high"],i["quote"][:180],i["year_quote"]) for i in K[k][1]])
if __name__=="__main__":
    P=json.load(open(sys.argv[2])); P={k:(v["passage"] if isinstance(v,dict) else v) for k,v in P.items()}; main(json.load(open(sys.argv[1])),P,{json.loads(l)["id"]:json.loads(l) for l in open(sys.argv[3])},len(sys.argv)>4)
