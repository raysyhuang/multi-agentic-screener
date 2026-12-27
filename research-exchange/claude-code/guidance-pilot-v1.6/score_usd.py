"""Extra currency-aware check asked for by Codex (reviews/2026-12-27-codex-on-v1.6-pilot-code.md). Reported beside score.py, never instead of it.
An explicit currency must be dollars; a null currency is unknown and does not count as USD. Same arguments as score.py."""
import sys,json
import score
from validate import check
def usd(a,p):
    if a is None: return set()
    k=[i for i in check(a,p)[0] if i["currency"] and i["currency"].upper().replace("US$","USD").replace("$","USD").strip() in("USD","US DOLLARS","U.S. DOLLARS","DOLLARS")]
    out=set()
    for i in k: out|={x[:3] for x in score.model({"items":[i]},p)}
    return out
if __name__=="__main__":
    L,P,M,R=[json.load(open(f)) if f.endswith(".json") else {json.loads(x)["id"]:json.loads(x) for x in open(f)} for f in sys.argv[1:5]]
    P={x["id"]:x["passage"] for x in P}; A={k:usd(v["answer"],P[k]) for k,v in M.items()}; G={k:{x[:3] for x in score.lab(l) if x[4]=="USD"} for k,l in L.items()}
    pos=[k for k in G if G[k]]; neg=[k for k in G if not G[k]]; f=[k for k in pos if A[k]]
    print("found",len(f),len(pos),"exact",sum(A[k]==G[k] for k in f),len(f),"invented",sum(bool(A[k]) for k in neg),len(neg))
