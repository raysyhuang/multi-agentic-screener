"""G-v1.8-count reader, from guidance-count-v1.7/run.py. Changes: EPS prompt and schema; 1,200 calls in all, 250 for runs named tune*; other runs need the frozen prompt hash in prompt.sha256.
G-v1.6-pilot reader: one release per `codex exec` call, one at a time, resumable. Usage: run.py NAME WORK requests.json   ([{id, passage}])
Every call is logged in WORK/calls.csv; the plan allows 1,200 in all. Raw event logs stay local."""
import sys,os,json,csv,subprocess,tempfile,time,hashlib,shutil,re
H=os.path.dirname(os.path.abspath(__file__)); NAME,W,RQ=sys.argv[1:4]; CAP=1200
FLAGS=open(H+"/../guidance-pilot-v1.6/codex_flags.txt").read().split("\n"); FLAGS=[f for f in FLAGS if f]; PROMPT=open(H+"/prompt.txt").read(); TUNE=NAME.startswith("tune"); assert TUNE or hashlib.sha256(PROMPT.encode()).hexdigest()==open(H+"/prompt.sha256").read().split()[0],"prompt is not the frozen one"
SRC=H+"/../../claude/prereg-guidance-20261227/schema_v1.8-eps.json"; assert hashlib.sha256(open(SRC,"rb").read()).hexdigest()=="7659259461a08cdff2ad3577a20f8655a5f2091deca7e95894a3fd94a4cc5a76"
SCH=W+"/schema.json"; json.dump({k:v for k,v in json.load(open(SRC)).items() if k!="$comment"},open(SCH,"w"))
ENV={k:v for k,v in os.environ.items() if not k.startswith(("OPENAI","CODEX","ANTHROPIC","CLAUDE"))}   # plan sign-in only, never a key
ver=lambda:subprocess.run(["codex","--version"],capture_output=True,text=True,env=ENV).stdout.strip()
LOG=W+"/calls.csv"; os.makedirs(f"{W}/{NAME}",exist_ok=True)
if not os.path.exists(LOG): csv.writer(open(LOG,"w")).writerow("n time run id attempt version prompt_sha status tools input_tokens output_tokens reasoning_tokens seconds".split())
rows=list(csv.DictReader(open(LOG))); n=len(rows); V=ver(); old={r["version"] for r in rows if r["run"]==NAME}; assert old<={V},("Codex version changed",old,V); PS=hashlib.sha256(PROMPT.encode()).hexdigest()[:16]
assert {r["prompt_sha"] for r in rows if r["run"]==NAME}<={PS},"prompt changed inside a run"
OUT=f"{W}/{NAME}.jsonl"; done={json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set(); tried={}
for r in rows:
    if r["run"]==NAME and r["status"]!="limit": tried[r["id"]]=tried.get(r["id"],0)+1
Q=json.load(open(RQ)); print(NAME,len(Q),"requests,",len(done),"done, calls used",n,V,PS,flush=True)
def valid(a):
    s=json.load(open(SCH))["properties"]["items"]["items"]
    return isinstance(a,dict) and set(a)=={"accession","items"} and all(set(i)==set(s["required"]) and all(i[k] in v["enum"] for k,v in s["properties"].items() if "enum" in v) for i in a["items"])
for k,x in enumerate(Q):
    if x["id"] in done: continue
    for att in range(tried.get(x["id"],0)+1,3):
        if TUNE and sum(q["run"].startswith("tune") for q in csv.DictReader(open(LOG)))>=250: raise SystemExit("STOP: 250 tuning calls used")
        if n>=CAP: raise SystemExit("STOP: 1,200 calls used")
        if ver()!=V: raise SystemExit("STOP: Codex version changed mid-run")
        d=tempfile.mkdtemp(prefix="cx_"); t=time.time()
        try: p=subprocess.run(["codex","exec",*FLAGS,"--output-schema",SCH,"-"],input=f"{PROMPT}\naccession: R{k:06d}\n<release>\n{x['passage']}\n</release>\n",capture_output=True,text=True,cwd=d,env=ENV,timeout=240); o,e,rc=p.stdout,p.stderr,p.returncode
        except subprocess.TimeoutExpired as z: o,e,rc=(z.stdout or b"").decode() if isinstance(z.stdout,bytes) else (z.stdout or ""),"timeout",-1
        shutil.rmtree(d,ignore_errors=True); n+=1; E=[json.loads(l) for l in o.splitlines() if l.startswith("{")]; open(f"{W}/{NAME}/{x['id']}_{n}.jsonl","w").write(o); open(f"{W}/{NAME}/{x['id']}_{n}.err","w").write(e)
        it=[q["item"] for q in E if q.get("type") in("item.completed","item.started") and "item" in q]; tools=sorted({i["type"]+":"+str(i.get("tool","")) for i in it if i["type"] not in("agent_message","reasoning","error")})
        msg=[i["text"] for i in it if i["type"]=="agent_message"]; u=next((q["usage"] for q in E if q.get("type")=="turn.completed"),{}); a=None
        try: a=json.loads(msg[-1]) if msg else None
        except ValueError: pass
        lim=re.search(r"usage limit|rate limit|quota|limit reached",o[-3000:]+e[-3000:],re.I) if rc or not u else None
        warn=re.search(r"violat|suspend|unusual activity|restricted",e+" ".join(str(q) for q in E if q.get("type") in("error","turn.failed")),re.I) if rc or not u else None
        st="tool_used" if tools else "ok" if rc==0 and u and valid(a) else "limit" if lim else "failed"
        csv.writer(open(LOG,"a")).writerow([n,time.strftime("%FT%T%z"),NAME,x["id"],att,V,PS,st,"|".join(tools),u.get("input_tokens"),u.get("output_tokens"),u.get("reasoning_output_tokens"),round(time.time()-t,1)])
        if warn: raise SystemExit("STOP: possible account warning, tell Ray: "+warn[0])
        if st=="limit": raise SystemExit("PAUSED: plan usage limit; run again after the reset")
        if st!="failed" or att==2:
            open(OUT,"a").write(json.dumps(dict(id=x["id"],k=k,status=st,answer=a if st=="ok" else None))+"\n"); break
        if n<=5 or att==1: print("  failed",x["id"],rc,(e[-400:] or o[-400:]).replace("\n"," "),flush=True)
print("finished",NAME,"calls used",n)
