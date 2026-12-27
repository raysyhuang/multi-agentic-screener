"""Section 3 excludes units. The vendor labels partnership units as common stock, so drop them by dated name.
Also applies rejected_links.csv in code. Usage: exclude_units.py link_check.csv sec_filings.json REJECTED.csv OUT.csv"""
import csv,sys,re,json,collections
LP=re.compile(r"\bL\.?\s?P\.?(?=\W|$)|limited partner",re.I); UN=re.compile(r"\bunits?\b",re.I)
KEEP={"UNT","STAY","BAMR"}   # Unit Corp; paired common shares; a Bermuda company whose name mentions Partners
L=list(csv.DictReader(open(sys.argv[1]))); F=json.load(open(sys.argv[2])); bad={(r["cik"],r["quarter"],r["ticker"]) for r in csv.DictReader(open(sys.argv[3]))}
Y=collections.defaultdict(collections.Counter); out=[]; ex=collections.defaultdict(int)
for r in L:
    linked=r["status"].startswith("name_ok") and (r["cik"],r["quarter"],r["ticker"]) not in bad; q=r["quarter"]; a=f"{q[:4]}-{3*int(q[5])-2:02d}-01"; b=f"{q[:4]}-{3*int(q[5]):02d}-31"; dated=""
    if linked:
        e=F[r["cik"]]; dated=" / ".join([n for n,f,t in e[1] if t>=a and f<=b] or [e[0]])
    unit=r["ticker"] not in KEEP and bool(LP.search(r["vendor_name"]) or UN.search(r["vendor_name"]) or (dated and all(LP.search(n) for n in dated.split(" / "))))
    if unit: ex[(r["ticker"],r["vendor_name"][:34],dated[:34])]+=1; continue
    r["linked"]=int(linked); out.append(r)
    for k in(q[:4],"All"):
        c=Y[k]; c["n"]+=1; c["L"]+=linked; c["R"]+=linked and r["release_202"]=="1"; c["d"]+=r["later_stopped"]=="1"; c["dL"]+=linked and r["later_stopped"]=="1"
print("excluded rows",sum(ex.values()),"tickers",len({k[0] for k in ex})); print("only by dated SEC name:",[k for k in ex if not LP.search(k[1]) and not UN.search(k[1])])
for k,c in sorted(Y.items()): print(f"| {k} | {c['n']:,} | {100*c['L']/c['n']:.1f}% | {100*c['dL']/c['d']:.1f}% | {100*c['R']/c['n']:.1f}% | {100*c['R']/c['L']:.1f}% |")
w=csv.DictWriter(open(sys.argv[4],"w"),out[0].keys()); w.writeheader(); w.writerows(out)
