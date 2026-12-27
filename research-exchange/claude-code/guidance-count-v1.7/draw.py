"""Draw the 600 company-quarters of COUNT_v1.7 from filing metadata only. Usage: draw.py WORK. Writes sample_600.csv here."""
import sys,json,csv,random,os,io,zipfile
W=sys.argv[1]; F=json.load(open(W+"/sec_filings.json")); A,Z="2017-01-01","2023-08-31"
lk={(r["cik"],r["quarter"]) for r in csv.DictReader(open(W+"/universe_v2.csv")) if r["linked"]=="1"}; first={}
for c in {c for c,_ in lk}:
    for d,f,it,a,t in sorted(F[c][3],key=lambda x:(x[0],x[4])):
        k=(c,f"{d[:4]}Q{(int(d[5:7])-1)//3+1}")
        if A<=d<=Z and f=="8-K" and "2.02" in it.split(",") and k in lk: first.setdefault(k,(d,a,t))
K=sorted(first); print("frame",len(K)); assert len(K)==60794
s=random.Random(20261231).sample(K,600); z=zipfile.ZipFile(W+"/sec/submissions.zip"); sic={}
for c in {c for c,_ in s}: sic[c]=json.loads(z.read(f"CIK{c}.json")).get("sic","")
w=csv.writer(open(os.path.dirname(os.path.abspath(__file__))+"/sample_600.csv","w")); w.writerow("n cik quarter company sic filed accession".split())
for n,(c,q) in enumerate(s,1): w.writerow([n,c,q,F[c][0],sic[c],first[(c,q)][0],first[(c,q)][1]])
print("companies",len(sic),"no SIC",sum(not v for v in sic.values()),"trusts 6798",sum(sic[c]=="6798" for c,_ in s))
