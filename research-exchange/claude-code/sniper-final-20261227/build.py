"""Stage 1: panel, membership, regime, signals. Computes NO trade returns. Usage: build.py REPO ARCHIVE OUT"""
import sys,json,gzip,csv,io,zipfile,pickle,urllib.request,time
from pathlib import Path
from datetime import date,timedelta
import numpy as np,pandas as pd
REPO,ARC,OUT=map(Path,sys.argv[1:4]); V="2026-10-06"; G=REPO/"outputs/pit_universe"/V/"raw"; OUT.mkdir(exist_ok=True); t0=time.time()
def log(*a): print(round(time.time()-t0),*a,flush=True)
mp=OUT/"membership.pkl"
if not mp.exists():
    sys.path.insert(0,str(REPO)); import scripts.pit_universe_phase_a as P
    P.ROOT=REPO/"outputs/pit_universe"; m=P.build_membership(V); e=P.mcap_estimates(V,m)
    pickle.dump({d:[(t,e[(d,t)]) for t in r["eligible_pre_mcap"] if e[(d,t)] is None or e[(d,t)]>3e8] for d,r in m.items()},open(mp,"wb")); log("membership")
M=pickle.load(open(mp,"rb")); names=sorted({t for r in M.values() for t,_ in r}|{"SPY","QQQ"}); ix={t:i for i,t in enumerate(names)}
pp=OUT/"panel.npz"
if not pp.exists():
    fs=sorted((G/"grouped").glob("*.json.gz")); A=np.full((5,len(fs),len(names)),np.nan); R=np.full((2,len(fs),len(names)),np.nan)
    for k,f in enumerate(fs):
        for b in json.load(gzip.open(f)).get("results") or []:
            i=ix.get(b.get("T"))
            if i is not None and all(b.get(x) is not None for x in "ohlcv"): A[:,k,i]=[b[x] for x in "ohlcv"]
        g=G/"grouped_raw"/f.name
        if g.exists():
            for b in json.load(gzip.open(g)).get("results") or []:
                i=ix.get(b.get("T"))
                if i is not None and b.get("c") is not None and b.get("v") is not None: R[:,k,i]=b["c"],b["v"]
    np.savez(pp,A=A,R=R,dates=np.array([f.name[:10] for f in fs])); log("panel",A.shape)
z=np.load(pp); A,R,ds=z["A"],z["R"],z["dates"]; nd=len(ds); D=[date.fromisoformat(x) for x in ds]; dix={d:k for k,d in enumerate(D)}
elig=np.zeros((nd,len(names)),bool)
for d,r in M.items():
    for t,_ in r: elig[dix[d],ix[t]]=True
# regime
def fred(s):
    p=OUT/f"{s}.csv"
    if not p.exists(): p.write_bytes(urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2015-12-01",timeout=60).read())
    x=pd.read_csv(p); x.columns=["d","v"]; return pd.to_numeric(x.v,errors="coerce").set_axis(pd.to_datetime(x.d)).dropna().reindex(pd.to_datetime(ds),method="ffill").values
vix,ys=fred("VIXCLS"),fred("T10Y2Y")
C={}; cols="score_live score_design atrp atr close ok seg".split()
F={c:np.full((nd,len(names)),np.nan) for c in cols}
spyc=A[3][:,ix["SPY"]]; spyroc=pd.Series(spyc).pct_change(10,fill_method=None).values*100
def ema(x,n): return pd.Series(x).ewm(alpha=1/n,adjust=False).mean().values
above=np.full((nd,len(names)),np.nan)
for t,i in ix.items():
    k=np.flatnonzero(~np.isnan(A[3][:,i])); 
    if len(k)<21: continue
    for sg in np.split(k,np.flatnonzero(np.diff(k)>11)+1):
        if len(sg)<21: continue
        o,h,l,c,v=A[:,sg,i]; F["seg"][sg,i]=sg[0]; s=pd.Series(c); above[sg,i]=np.where(np.arange(len(sg))>=19,(c>s.rolling(20).mean().values)*1.,np.nan)
        if len(sg)<200: continue
        pc=np.r_[np.nan,c[:-1]]; tr=np.nanmax([h-l,abs(h-pc),abs(l-pc)],axis=0); tr[0]=tr[1] if len(tr)>1 else 0; atr=ema(tr,14); ap=atr/c*100
        dlt=np.r_[0,np.diff(c)]; up,dn=ema(np.maximum(dlt,0),14),ema(np.maximum(-dlt,0),14); rsi=100*up/np.where(up+dn==0,np.nan,up+dn)
        r1=s.pct_change().abs(); roc=s.pct_change(10).values*100; s50,s200=s.rolling(50).mean().values,s.rolling(200).mean().values
        vs=pd.Series(v); v20=vs.rolling(20).mean().values; w=s.rolling(20).std()/s.rolling(20).mean(); W=w.values; bb=np.full(len(c),50.)
        if len(c)>=80:
            sw=np.lib.stride_tricks.sliding_window_view(W,60); p=(sw<=sw[:,-1:]).sum(1)/np.maximum((~np.isnan(sw)).sum(1),1); good=(~np.isnan(sw)).sum(1)>=20
            b=np.where(p<=.2,100,np.where(p<=.4,70,np.maximum(0,50-(p-.4)*100))); bb[59:]=np.where(good&~np.isnan(sw[:,-1]),b,50)
        slope=sum((4-j-2+0)*vs.shift(j+1).values for j in range(5)); dec=slope<0; ex=v>1.5*v20
        vsc=np.where(dec&ex,100,np.where(dec,60,np.where(ex,70,50)))
        rd=roc-spyroc[sg]; rs=np.where(rd>5,100,np.where(rd>2,80,np.where(rd>0,60,np.maximum(0,40+rd*5)))); rs=np.where(np.isnan(rd),50,rs)
        a50=c>s50; tr_=np.where(a50&(s50>s200),100,np.where(a50,60,np.where(c>s200,40,10)))
        ms=np.where((rsi>=40)&(rsi<=65),100,np.where((rsi>=30)&(rsi<40),60,np.where((rsi>65)&(rsi<=75),50,20)))
        base=vsc*.25+rs*.2+tr_*.15+ms*.1
        r=r1.values; bad=np.zeros(len(c),bool)
        for q in(.5,.333,.25,.2): bad|=abs(r-q)<.05
        nb=pd.Series(bad*1.).rolling(30,min_periods=1).max().values>0; big=r1.rolling(205,min_periods=1).max().values>.5
        dv=(s*vs).rolling(20).mean().values
        rawv20=v20*R[1][sg,i]/np.where(v==0,np.nan,v)
        ok=(np.arange(len(c))>=199)&~nb&~big&(dv>=2e6)&(R[0][sg,i]*R[1][sg,i]>=1e7)&(rawv20>=5e5)
        F["score_live"][sg,i]=np.round(base+15,2); F["score_design"][sg,i]=np.round(base+bb*.3,2); F["atrp"][sg,i]=ap; F["atr"][sg,i]=atr; F["close"][sg,i]=c; F["ok"][sg,i]=ok
log("features")
sys.path.insert(0,str(ARC)); from src.features.regime import classify_regime
br=np.array([np.nanmean(above[k][elig[k]]) if elig[k].any() else np.nan for k in range(nd)]); reg=np.array(["none"]*nd,object)
for k in range(nd):
    if not elig[k].any(): continue
    f=lambda x:pd.DataFrame({"close":A[3][max(0,k-60):k+1,ix[x]]})
    reg[k]=classify_regime(f("SPY"),f("QQQ"),vix=vix[k],yield_spread=ys[k],breadth_score=round(br[k],4)).regime.value
# SEC earnings dates through the vendor's dated CIK
ep=OUT/"earn.pkl"
if not ep.exists():
    ck={}
    for q in sorted((G/"details").iterdir()):
        for f in q.glob("*.json.gz"):
            c=(json.load(gzip.open(f)).get("results") or {}).get("cik")
            if c: ck[(f.name[:-8],q.name)]=str(c).zfill(10)
    Z=zipfile.ZipFile(REPO/"outputs/guidance_g15/sec/submissions.zip"); have=set(Z.namelist()); E={}
    for c in set(ck.values()):
        n=f"CIK{c}.json"
        if n not in have: continue
        j=json.loads(Z.read(n)); x=[j["filings"]["recent"]]+[json.loads(Z.read(y["name"])) for y in j["filings"]["files"] if y["name"] in have and y["filingTo"]>="2017"]
        E[c]=sorted({a for p in x for a,b,it in zip(p["filingDate"],p["form"],p["items"]) if b.startswith("8-K") and "2.02" in it and a>="2016-12"})
    pickle.dump((ck,E),open(ep,"wb")); log("earnings dates",len(ck),len(E))
ck,E=pickle.load(open(ep,"rb")); ear=np.zeros_like(elig); nocov=0; tot=0
import bisect
pool=elig&(F["ok"]==1)&(F["atrp"]>=5)&np.isin(reg,["bull","choppy"])[:,None]
for k,i in zip(*np.nonzero(pool)):
    d=D[k]; c=ck.get((names[i],f"{d.year}-Q{(d.month-1)//3+1}")); L=E.get(c) or []; tot+=1; nocov+=not L
    j=bisect.bisect_right(L,ds[k]); ear[k,i]=j<len(L) and L[j]<=(d+timedelta(8)).isoformat()
pool&=~ear; log("pool stock-days",int(pool.sum()),"before earnings",tot,"no SEC dates",nocov)
for a in("live","design"):
    q=pool&(F["score_"+a]>=70); y=pd.Series(q.sum(1)).groupby([d.year for d in D]).sum(); print(a,"qualifying stock-days",int(q.sum()),dict(y[y>0]))
print("regime days",pd.Series(reg).value_counts().to_dict())
np.savez(OUT/"signals.npz",pool=pool,reg=reg.astype(str),names=np.array(names),dates=ds,**F)
# parity with the archived scorer
from src.features.technical import compute_all_technical_features as feat, latest_features
from src.signals.sniper import score_sniper
rng=np.random.default_rng(1); kk,ii=np.nonzero(elig&(F["ok"]==1)); S=rng.choice(len(kk),400,replace=False); hit={"live":0,"design":0}; miss=[]
for n in S:
    k,i=kk[n],ii[n]; x=np.flatnonzero(~np.isnan(A[3][:k+1,i])); x=x[x>=F["seg"][k,i]][-206:]
    df=feat(pd.DataFrame(dict(date=pd.to_datetime(ds[x]),open=A[0][x,i],high=A[1][x,i],low=A[2][x,i],close=A[3][x,i],volume=A[4][x,i]))); sp=pd.DataFrame({"close":spyc[k-20:k+1]})
    for a in hit:
        g=df.rename(columns={"BBB_20_2.0_2.0":"BBB_20_2.0"}) if a=="design" else df
        s=score_sniper(names[i],g,latest_features(df),regime="bull",spy_df=sp,atr_pct_floor=0,min_avg_volume=0); m=F["score_"+a][k,i]
        good=(s is None and m<60.01) or (s is not None and abs(s.score-m)<.06); hit[a]+=good
        if not good and len(miss)<8: miss.append((a,names[i],ds[k],s and s.score,m,s and s.components))
print("parity",hit,"of 400"); [print(" ",x) for x in miss]; log("done")
