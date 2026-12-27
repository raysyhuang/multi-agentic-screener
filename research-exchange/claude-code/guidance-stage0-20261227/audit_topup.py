"""G-v1.5 section 3, second audit: 200 tickers drawn from ALL that later stopped trading, linked or not (the first audit wrongly drew only from accepted links).
Unit: ticker, then one random quarter. This script only gathers evidence; each case is settled by hand as right, wrong or cannot tell. Only "right" counts.
Is the ticker printed in the linked company's own 10-K/10-Q of that time?
Usage: MAS_ROOT=... identity_check.py link_check.csv submissions.zip outdir . Random sample, fixed seed, one quarter per company."""
import sys,os,csv,json,zipfile,random,re,html
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from sec_client import open_url
L,Z,OUT=sys.argv[1:4]; z=zipfile.ZipFile(Z); by={}
for r in csv.DictReader(open(L)):
    if r["later_stopped"]=="1": by.setdefault(r["ticker"],[]).append(r)
rng=random.Random(20261228); S=[rng.choice(by[c]) for c in rng.sample(sorted(by),200)]
def pick(r):
    if not r["cik"]: return []
    j=json.loads(z.read(f"CIK{int(r['cik']):010d}.json")); P=[j["filings"]["recent"]]+[json.loads(z.read(f["name"])) for f in j["filings"]["files"] if f["filingTo"]>="2016-01-01" and f["filingFrom"]<="2024-06-30"]
    q=int(r["quarter"][:4])*4+int(r["quarter"][5]); c=[]
    for p in P:
        for a,d,f,doc in zip(p["accessionNumber"],p["filingDate"],p["form"],p["primaryDocument"]):
            if f in("10-K","10-K405","10-KT","10-Q","20-F","40-F","8-K") and doc and "2016-01-01"<=d<="2023-12-29":
                k=abs(int(d[:4])*4+(int(d[5:7])-1)//3+1-q); w={"10-K":0,"10-KT":0,"20-F":0}.get(f,3 if f!="8-K" or d<"2019-09-01" else 1)
                if k<=5: c.append((w+k*.5,d,f,a,doc))
    return sorted(c)[:3]
def text(r,c):
    p=f"{OUT}/sec/idcheck/{c[3]}.txt"
    if not os.path.exists(p):
        b=open_url(f"https://www.sec.gov/Archives/edgar/data/{int(r['cik'])}/{c[3].replace('-','')}/{c[4]}").read(12_000_000).decode("utf8","replace")
        t=re.sub(r"\s+"," ",html.unescape(re.sub(r"<[^>]+>"," ",b))); open(p,"w").write(t)
    return open(p).read()
def look(x):
    r,cs=x; t=r["ticker"]; base=re.split(r"[.\-]",t)[0]; last=""
    for c in cs:
        try: s=text(r,c)
        except Exception as e: last=str(e)[:80]; continue
        hits=[m for m in re.finditer(r"(?<![A-Za-z0-9])["+base[0]+"]"+re.escape(base[1:])+r"(?![A-Za-z0-9])",s)]
        good=[m for m in hits if re.search(r"symbol|NYSE|Nasdaq|ticker|Stock Exchange",s[max(0,m.start()-260):m.end()+160],re.I)]
        if good: m=good[0]; return r,"found",c[1]+" "+c[2],s[max(0,m.start()-90):m.end()+25]
        o=re.search(r"(under the (?:trading |ticker )?symbols?.{0,60})",s,re.I); last=(c[1]+" "+c[2]+" | "+(o.group(1) if o else "no symbol phrase"))
    return r,"not_found",last if cs else "no filing",""
T={(x["ticker"],x["quarter"]) for x in csv.DictReader(open(sys.argv[4])) if x["eligible"]=="yes"}; S=[x for t in by for x in by[t] if (t,x["quarter"]) in T]
sel=[(r,pick(r)) for r in S]
with ThreadPoolExecutor(6) as ex: res=list(ex.map(look,sel))
w=csv.writer(open(OUT+"/audit_topup.csv","w")); w.writerow("cik quarter ticker vendor_name sec_name link_status result source quote".split())
for r,a,b,q in res: w.writerow((r["cik"],r["quarter"],r["ticker"],r["vendor_name"],r["sec_name"],r["status"],a,b,q)); print(r["ticker"],r["quarter"],r["cik"],"|",r["vendor_name"],"|",r["sec_name"],r["status"],"|",a,b,"\n    ",q)
