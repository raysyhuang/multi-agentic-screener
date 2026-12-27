"""G-v1.5 step 3b: are the vendor's dated CIKs right? Names, filing activity and Item 2.02 filings from the SEC bulk submissions file. No prices.
Usage: link_check.py denominator.csv submissions.zip outdir"""
import sys,csv,json,zipfile,re,collections,datetime as dt
from concurrent.futures import ProcessPoolExecutor
DEN,ZIP,OUT=sys.argv[1:4]
STOP=set("inc incorporated corp corporation co company companies ltd limited plc llc lp l p n v nv sa s a ag se the of and class common stock ordinary shares share holdings holding group trust reit de new a b c cl com units representing par value each capital voting non american depositary beneficial interest".split())
def toks(n):
    n=re.sub(r"/[A-Za-z ]{2,}/?"," ",n or "").lower().replace("&"," ").replace("'","").replace(".","")
    return [w for w in re.sub(r"[^a-z0-9]+"," ",n).split() if w not in STOP]
def same(a,b):
    a,b=toks(a),toks(b)
    if not a or not b: return False
    ja,jb="".join(a),"".join(b)
    return ja==jb or (min(len(ja),len(jb))>=4 and (ja.startswith(jb) or jb.startswith(ja))) or len(set(a)&set(b))/min(len(set(a)),len(set(b)))>=.5
def qend(q): y,k=int(q[:4]),int(q[5]); return f"{y}-{3*k-2:02d}-01",f"{y}-{3*k:02d}-31"
KEEP=("8-K","8-K/A","10-Q","10-K","10-KT","10-QT","6-K","20-F","40-F")
def work(ciks):
    z=zipfile.ZipFile(ZIP); out={}
    for c in ciks:
        try: j=json.loads(z.read(f"CIK{int(c):010d}.json"))
        except KeyError: out[c]=None; continue
        parts=[j["filings"]["recent"]]
        for f in j["filings"]["files"]:
            if f["filingTo"]>="2015-12-01" and f["filingFrom"]<="2024-01-31": parts.append(json.loads(z.read(f["name"])))
        fl=[]
        for r in parts:
            for a,d,t,fm,it in zip(r["accessionNumber"],r["filingDate"],r["acceptanceDateTime"],r["form"],r["items"]):
                if fm in KEEP and "2015-12-01"<=d<="2023-12-29": fl.append((d,fm,it or "",a,t))
        out[c]=(j["name"],[(x["name"],x["from"][:10],x["to"][:10]) for x in j.get("formerNames",[])],j.get("fiscalYearEnd"),sorted(set(fl)),j.get("stateOfIncorporation"),j.get("tickers"))
    return out
if __name__=="__main__":
    rows=list(csv.DictReader(open(DEN))); ciks=sorted({r["cik"] for r in rows if r["cik"]})
    ch=[ciks[i:i+60] for i in range(0,len(ciks),60)]; E={}
    with ProcessPoolExecutor(5) as ex:
        for o in ex.map(work,ch): E.update(o)
    tk=collections.defaultdict(set)
    for r in rows:
        if r["cik"]: tk[(r["quarter"],r["ticker"])].add(r["cik"])
    Y=collections.defaultdict(collections.Counter); res=[]
    for r in rows:
        y=r["quarter"][:4]; e=E.get(r["cik"]) if r["cik"] else None; a,b=qend(r["quarter"])
        if not r["cik"]: st="no_link"
        elif e is None: st="cik_not_at_sec"
        else:
            nm=[n for n,f,t in e[1] if t>=a and f<=b]+[e[0]]; allnm=[e[0]]+[n for n,_,_ in e[1]]
            d0=(dt.date.fromisoformat(a)-dt.timedelta(120)).isoformat(); d1=(dt.date.fromisoformat(b[:8]+"28")+dt.timedelta(120)).isoformat()
            act=[f for f in e[3] if d0<=f[0]<=d1 and f[1]!="8-K/A"]
            st="no_filings_then" if not act else "name_ok_dated" if any(same(r["name"],n) for n in nm) else "name_ok_other_date" if any(same(r["name"],n) for n in allnm) else "name_differs"
        us=e and any(f[1].startswith("10-") for f in e[3] if a[:4]<=f[0][:4]<=str(int(a[:4])+1)); fpi=bool(e) and not us and any(f[1] in("6-K","20-F","40-F") for f in e[3])
        rel=bool(e) and any(a<=f[0]<=b and f[1]=="8-K" and "2.02" in f[2].split(",") for f in e[3])
        dead=r["later_stopped"]=="True"; res.append((r["cik"],r["quarter"],r["ticker"],r["name"],e[0] if e else "",st,int(rel),int(fpi),int(dead)))
        for k in (y,"ALL"):
            Y[k]["n"]+=1; Y[k][st]+=1; Y[k]["dead"]+=dead; Y[k]["dead_ok"]+=dead and st.startswith("name_ok")
            if st.startswith("name_ok"): Y[k]["L"]+=1; Y[k]["rel"]+=rel; Y[k]["fpi"]+=fpi; Y[k]["relus"]+=rel and not fpi
    for k,v in sorted(Y.items()):
        ok=v["name_ok_dated"]+v["name_ok_other_date"]
        print(k,"n",v["n"],"| names agree %.2f%% (stopped later %.2f%%)"%(100*ok/v["n"],100*v["dead_ok"]/max(1,v["dead"])),"| differs",v["name_differs"],"nofilings",v["no_filings_then"],"notSEC",v["cik_not_at_sec"],"nolink",v["no_link"],"other_date",v["name_ok_other_date"],"| 2.02 found %.1f%%, without foreign filers %.1f%% (foreign %d)"%(100*v["rel"]/v["L"],100*v["relus"]/(v["L"]-v["fpi"]),v["fpi"]))
    csv.writer(open(OUT+"/link_check.csv","w")).writerows([("cik","quarter","ticker","vendor_name","sec_name","status","release_202","foreign_filer","later_stopped")]+res)
    json.dump({c:e for c,e in E.items() if e},open(OUT+"/sec_filings.json","w"))
    seen=set(); print("differs sample:")
    for x in res:
        if x[5]=="name_differs" and x[0] not in seen and len(seen)<45: seen.add(x[0]); print("  ",x[1],x[2],"|",x[3],"|",x[4])
    print("companies with a differing name",len({x[0] for x in res if x[5]=="name_differs"}))
