"""G-v1.5 section 3: company-quarter denominator, 2017-01 to 2023-08 only. Reads no price after 2023-08-31."""
import sys,glob,gzip,json,os,re,collections,csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R,OUT=sys.argv[1:3]
def day(p):
    j=json.loads(gzip.open(p).read())["results"]; d=os.path.basename(p)[:10]
    raw=R+"/raw/grouped_raw/"+d+".json.gz"
    c={x["T"]:x["c"] for x in json.loads(gzip.open(raw).read())["results"]} if os.path.exists(raw) else {}
    return d,{x["T"]:x["c"]*x["v"] for x in j},c
def month(m):
    out={}
    for p in glob.glob(f"{R}/raw/reference/{m}/*.json.gz"):
        for x in json.loads(gzip.open(p).read()).get("results",[]): out[x["ticker"]]=(x.get("type"),x.get("cik"),x.get("share_class_figi"),x.get("name"),x.get("primary_exchange"))
    return m,out
if __name__=="__main__":
    fs=[p for p in sorted(glob.glob(R+"/raw/grouped/*.json.gz")) if "2016-11-15"<=os.path.basename(p)[:10]<="2023-08-31"]
    ms=sorted(m for m in os.listdir(R+"/raw/reference") if re.fullmatch(r"\d{4}-\d\d",m) and m<="2023-08")
    with ProcessPoolExecutor(6) as e: D=list(e.map(day,fs,chunksize=20)); ref=dict(e.map(month,ms))
    print("sessions",len(D),"months",len(ms),"ref rows",sum(map(len,ref.values())))
    win=collections.defaultdict(lambda:collections.deque(maxlen=20)); q={}
    last={}
    for i,(d,dv,c) in enumerate(D):
        # eligibility before session d uses bars up to d-1
        if d>="2017-01-01" and i:
            pd_,_,pc=D[i-1]; rm=ref[d[:7]]
            # The floor must be known before session d. The unadjusted archive starts 2017-01-03, so that one session has no earlier bar and qualifies nobody.
            if not pc and d!="2017-01-03": raise SystemExit("no unadjusted bars before "+d)
            for t,cl in pc.items():
                r=rm.get(t)
                if not r or r[0]!="CS" or cl<5: continue
                w=win[t]
                if len(w)==20 and w[-1][0]>=i-1 and w[0][0]>=i-25 and np.mean([x[1] for x in w])>=5e6:
                    k=(d[:4]+"Q"+str((int(d[5:7])-1)//3+1),t); q.setdefault(k,(r,np.mean([x[1] for x in w])))
        for t,x in dv.items(): win[t].append((i,x)); last[t]=d
    rows=[]; byc=collections.defaultdict(list)
    for (qq,t),(r,v) in q.items(): byc[(qq,r[1] or "NOCIK:"+t)].append((v,t,r))
    # dated CIK stability: one ticker carrying >1 CIK inside the window
    tc=collections.defaultdict(set)
    for m in ref.values():
        for t,r in m.items():
            if r[0]=="CS" and r[1]: tc[t].add(r[1])
    y=collections.defaultdict(collections.Counter)
    for (qq,cik),l in sorted(byc.items()):
        v,t,r=max(l); st="no_link" if cik.startswith("NOCIK") else "vendor_cik"
        dead=last[t]<"2023-08-25"; rows.append((("" if st=="no_link" else cik),qq,t,r[2] or "",st,dead,r[3],last[t],r[4]))
        y[qq[:4]][st]+=1; y[qq[:4]][("dead_" if dead else "alive_")+st]+=1
    for k,v in y.items(): print(k,dict(v),"linked %.2f%%"%(100*v["vendor_cik"]/(v["vendor_cik"]+v["no_link"])))
    t=sum(y.values(),collections.Counter()); print("ALL",dict(t),"linked %.2f%%"%(100*t["vendor_cik"]/(t["vendor_cik"]+t["no_link"])),"dead linked %.2f%%"%(100*t["dead_vendor_cik"]/(t["dead_vendor_cik"]+t["dead_no_link"])))
    print("companies",len({r[0] for r in rows if r[0]}),"dead companies",len({r[0] for r in rows if r[0] and r[5]}),"tickers with >1 CIK in window",sum(len(s)>1 for s in tc.values()))
    print("exchanges",collections.Counter(r[8] for r in rows))
    print("no-link sample",[(r[1],r[2],r[6]) for r in rows if r[4]=="no_link"][:12])
    w=csv.writer(open(OUT,"w")); w.writerow("cik quarter ticker share_class vendor_link later_stopped name last_bar exchange".split()); w.writerows(rows)
