"""Model step for G-v1.5 section 4: Batch API, fixed prompt, worst case reserved in spend.csv before anything is sent.
Usage: extract.py send|collect NAME workdir [requests.json]"""
import sys,os,json,csv,time,datetime,urllib.request,urllib.error,hashlib
HERE=os.path.dirname(os.path.abspath(__file__)); IN,OUT=.05e-6,.25e-6; MAXOUT=1200; CAP=float(os.environ.get("CAP","5"))
SCHEMA=json.load(open(HERE+"/../../claude/prereg-guidance-20261227/extraction_schema_v1.5.json")); SCHEMA.pop("$comment",None)
PROMPT=open(HERE+"/prompt.txt").read()
def key():
    for l in open(os.path.join(os.environ["MAS_ROOT"],".env")):
        if l.startswith("ANTHROPIC_API_KEY="): return l.split("=",1)[1].strip().strip("\"'")
def api(path,body=None):
    q=urllib.request.Request("https://api.anthropic.com/v1/messages"+path,data=json.dumps(body).encode() if body else None,headers={"x-api-key":key(),"anthropic-version":"2023-06-01","content-type":"application/json"})
    try: return urllib.request.urlopen(q,timeout=120).read()
    except urllib.error.HTTPError as e: raise SystemExit(f"API {e.code}: {e.read()[:600].decode()}")
def params(k,passage): return dict(model="claude-haiku-5-5",max_tokens=MAXOUT,system=PROMPT,messages=[dict(role="user",content=f"accession: R{k:06d}\n<release>\n{passage}\n</release>")],output_config=dict(effort="low",format=dict(type="json_schema",schema=SCHEMA)))
def ledger(W): 
    p=W+"/spend.csv"; return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def save(W,L):
    run=0.
    with open(W+"/spend.csv","w") as f:
        w=csv.DictWriter(f,["time","batch","batch_id","n","reserved_usd","actual_usd","running_total_usd"]); w.writeheader()
        for r in L: run+=float(r["actual_usd"] or r["reserved_usd"]); r["running_total_usd"]=f"{run:.4f}"; w.writerow(r)
if __name__=="__main__":
    cmd,name,W=sys.argv[1:4]; L=ledger(W)
    if cmd=="send":
        q=json.load(open(sys.argv[4])); assert len({x["id"] for x in q})==len(q) and name not in [r["batch"] for r in L]
        over=len(PROMPT)+len(json.dumps(SCHEMA))+400
        # The model sees a neutral ID; custom_id, which it does not see, ties the answer back to the filing.
        # 2.2 characters a token is a safe floor for this text; one full retry is reserved as well
        t=[(len(x["passage"])+over)/2.2 for x in q]; assert max(t)<100000
        res=2*sum(a*IN+MAXOUT*OUT for a in t); used=sum(float(r["actual_usd"] or r["reserved_usd"]) for r in L)
        print(f"{len(q)} requests, worst case ${res:.3f}, already used ${used:.3f}, cap ${CAP}")
        if used+res>CAP: raise SystemExit("STOP: would not fit under the cap")
        b=json.loads(api("/batches",dict(requests=[dict(custom_id=x["id"],params=params(k,x["passage"])) for k,x in enumerate(q)])))
        L.append(dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),batch=name,batch_id=b["id"],n=len(q),reserved_usd=f"{res:.4f}",actual_usd="")); save(W,L); print("sent",b["id"],"prompt sha256",hashlib.sha256(PROMPT.encode()).hexdigest()[:16])
    else:
        r=[x for x in L if x["batch"]==name][0]; end=time.time()+float(os.environ.get("WAIT","280"))
        while True:
            b=json.loads(api("/batches/"+r["batch_id"]))
            if b["processing_status"]=="ended": break
            if time.time()>end: raise SystemExit("still running "+str(b["request_counts"]))
            time.sleep(10)
        raw=api("/batches/"+r["batch_id"]+"/results"); open(f"{W}/raw_{name}.jsonl","wb").write(raw); R=[json.loads(l) for l in raw.splitlines()]
        U=[x["result"]["message"]["usage"] for x in R if x["result"]["type"]=="succeeded"]
        cost=sum(u["input_tokens"]*IN+u["output_tokens"]*OUT for u in U); r["actual_usd"]=f"{cost:.4f}"; save(W,L)
        o=sorted(u["output_tokens"] for u in U); i=[u["input_tokens"] for u in U]
        print("ended",b["request_counts"],"cost $%.4f"%cost,"input mean %.0f"%(sum(i)/len(i)),"output mean %.0f p95 %d max %d"%(sum(o)/len(o),o[int(.95*len(o))],o[-1]),"cut off",sum(x["result"]["message"]["stop_reason"]!="end_turn" for x in R if x["result"]["type"]=="succeeded"))
