import sys, math, json, numpy as np, pandas as pd
z=np.load(sys.argv[1]); dates,keys=z['dates'],z['keys']; o,h,l,c=[z[k].copy() for k in 'ohlc']; mem,junc=z['member'],z['junction']; T,N=c.shape
i=int(np.where(dates==20070613)[0][0])
for k in ['BBBY','IDXX','NTES','SGEN','SIAL','SIRI','XLNX']:
    n=int(np.where(keys==k)[0][0])
    for m in (o,h,l,c): m[i,n]=np.nan
def fwd(x,k):
    r=np.full_like(x,np.nan); r[:-k]=x[k:]; return r
def lag(x,k):
    r=np.full_like(x,np.nan); r[k:]=x[:-k]; return r
lr=np.log(c/lag(c,1))
s20=pd.DataFrame(lr).rolling(20,min_periods=18).std().values; s60=pd.DataFrame(lr).rolling(60,min_periods=55).std().values
adr=pd.DataFrame((h-l)/c).rolling(20,min_periods=18).mean().values
last=np.full((T,N),np.nan); mx=np.full((T,N),-np.inf); mn=np.full((T,N),np.inf); jf=np.zeros((T,N),bool)
done=np.zeros((T,N),bool); code=np.zeros((T,N)); px=np.full((T,N),np.nan); tgt,stp=1.10*c,0.95*c
for k in range(1,11):
    O,H,L,C=fwd(o,k),fwd(h,k),fwd(l,k),fwd(c,k)
    last=np.where(np.isfinite(C),C,last); mx=np.where(np.isfinite(H),np.maximum(mx,H),mx); mn=np.where(np.isfinite(L),np.minimum(mn,L),mn); jf[:-k]|=junc[k:]
    ok=np.isfinite(O)&np.isfinite(H)&np.isfinite(L)&~done
    gu=ok&(O>=tgt); gd=ok&(O<=stp); st=ok&~gu&~gd&(L<=stp); tg=ok&~gu&~gd&~st&(H>=tgt)
    px=np.where(gu|gd,O,px); px=np.where(st,stp,px); px=np.where(tg,tgt,px); code=np.where(gu|tg,1,code); code=np.where(gd|st,-1,code); done|=gu|gd|st|tg
R=last/c-1; pnl=np.where(done,px/c-1,R)
M={'touch_up':(mx>=1.10*c)*1.,'touch_dn':(mn<=0.90*c)*1.,'up10':(R>=.10)*1.,'dn10':(R<=-.10)*1.,'r10':R,'tgt_first':(code==1)*1.,'stop_first':(code==-1)*1.,'pnl':pnl}
rng=(dates>=20070103)&(dates<=20191231)
el=mem&np.isfinite(s20)&np.isfinite(s60)&np.isfinite(adr)&np.isfinite(R)&~jf&~junc&rng[:,None]
ev=el&(adr>=0.04)
print('eligible',int(el.sum()),'events',int(ev.sum()),'dates with events',int(ev.any(1).sum()),'tickers',int(ev.any(0).sum()))
blk=np.arange(T)//20; tix=np.where(rng)[0]; bs=np.unique(blk[tix]); bp={b:i for i,b in enumerate(bs)}; NB=len(bs)
dr=np.random.default_rng(20261220).integers(0,NB,size=(2000,NB)); out={}
for nm,sg in (('vol20',s20),('vol60',s60)):
    lv=np.log(sg); E={m:[] for m in M}; Cc={m:[] for m in M}; et=[]; drop=0
    for t in np.where(ev.any(1))[0]:
        e=np.where(ev[t])[0]; ct=np.where(el[t]&~ev[t])[0]
        if len(ct)==0: drop+=len(e); continue
        d=np.abs(lv[t,e][:,None]-lv[t,ct][None,:]); od=np.argsort(d,1,kind='mergesort')[:,:5]
        for j,n in enumerate(e):
            sel=od[j][d[j,od[j]]<=0.25]
            if len(sel)==0: drop+=1; continue
            for m,X in M.items(): E[m].append(X[t,n]); Cc[m].append(X[t,ct[sel]].mean())
            et.append(t)
    et=np.array(et); bb=np.array([bp[x] for x in blk[et]]); cnt=np.bincount(bb,minlength=NB).astype(float)
    print('\n== matched on',nm,' matched events',len(et),' dropped (no control in caliper)',drop)
    res={'n':len(et),'dropped':drop}
    for m in M:
        e_,c_=np.array(E[m]),np.array(Cc[m]); df=e_-c_; x=np.bincount(bb,weights=df,minlength=NB)[dr].sum(1)/cnt[dr].sum(1)
        lo,hi=np.nanpercentile(x,[2.5,97.5]); res[m]=dict(event=e_.mean(),control=c_.mean(),diff=df.mean(),lo=lo,hi=hi)
        print('%-10s event %6.2f%%  control %6.2f%%  diff %+6.2f [%+.2f, %+.2f]'%(m,100*e_.mean(),100*c_.mean(),100*df.mean(),100*lo,100*hi))
    out[nm]=res
json.dump(out,open(sys.argv[2],'w'),default=float)
