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
ret=c/lag(c,1)-1; lr=np.log(c/lag(c,1))
s60=pd.DataFrame(lr).rolling(60,min_periods=55).std().values; s1=lag(s60,1)
adr=pd.DataFrame((h-l)/c).rolling(20,min_periods=18).mean().values
# earnings
E=pd.read_csv(sys.argv[2]); E['d']=E.date.str.replace('-','').astype(int)
REN=[('SUNW','JAVA'),('WFMI','WFM'),('ERTS','EA'),('HANS','MNST'),('KFT','MDLZ'),('PCLN','BKNG'),('QVCA','QRTEA'),('CTRP','TCOM'),('SYMC','NLOK'),('FB','META'),('LINTA','QVCA'),('NWSA','FOXA'),('FISV','FI')]
by={s:g for s,g in E.groupby('symbol')}
def rows_for(k):
    seen={k}; ch=True
    while ch:
        ch=False
        for p,s in REN:
            if p in seen and s not in seen: seen.add(s); ch=True
            if s in seen and p not in seen: seen.add(p); ch=True
    fr=[by[s] for s in seen if s in by]
    return pd.concat(fr).drop_duplicates('d') if fr else None
react=np.zeros((T,N),bool); near=np.zeros((T,N),bool); pos_surp=np.zeros((T,N),bool); covered=np.zeros(N,bool)
for n,k in enumerate(keys):
    g=rows_for(str(k))
    if g is None or len(g)<8: continue
    covered[n]=True
    for d,tm,ea,ee in zip(g.d,g.time,g.epsActual,g.epsEstimated):
        j=int(np.searchsorted(dates,d))          # first session on/after date
        if tm=='bmo': cand=[j]
        elif tm=='amc': cand=[j+1 if j<T and dates[j]==d else j]
        else: cand=[j,j+1]
        for q in cand:
            if 0<=q<T: near[max(0,q-2):q+3,n]=True
        if tm in ('bmo','amc') and 0<=cand[0]<T:
            react[cand[0],n]=True
            if pd.notna(ea) and pd.notna(ee) and ea>ee: pos_surp[cand[0],n]=True
since=np.full((T,N),np.nan)
for n in range(N):
    lastr=-1
    for t in range(T):
        if react[t,n]: lastr=t
        if lastr>=0: since[t,n]=t-lastr
nxt_in=np.zeros((T,N),bool)
for k in range(1,11): nxt_in[:-k]|=react[k:]
# outcomes
last=np.full((T,N),np.nan); mx=np.full((T,N),-np.inf); mn=np.full((T,N),np.inf); jf=np.zeros((T,N),bool)
done=np.zeros((T,N),bool); code=np.zeros((T,N)); px=np.full((T,N),np.nan); tgt,stp=1.10*c,0.95*c
for k in range(1,11):
    O,H,L,C=fwd(o,k),fwd(h,k),fwd(l,k),fwd(c,k)
    last=np.where(np.isfinite(C),C,last); mx=np.where(np.isfinite(H),np.maximum(mx,H),mx); mn=np.where(np.isfinite(L),np.minimum(mn,L),mn); jf[:-k]|=junc[k:]
    ok=np.isfinite(O)&np.isfinite(H)&np.isfinite(L)&~done
    gu=ok&(O>=tgt); gd=ok&(O<=stp); st=ok&~gu&~gd&(L<=stp); tg=ok&~gu&~gd&~st&(H>=tgt)
    px=np.where(gu|gd,O,px); px=np.where(st,stp,px); px=np.where(tg,tgt,px); code=np.where(gu|tg,1,code); code=np.where(gd|st,-1,code); done|=gu|gd|st|tg
R=last/c-1; pnl=np.where(done,px/c-1,R)
M={'up10':(R>=.10)*1.,'dn10':(R<=-.10)*1.,'touch_up':(mx>=1.10*c)*1.,'touch_dn':(mn<=0.90*c)*1.,'r10':R,'tgt_first':(code==1)*1.,'stop_first':(code==-1)*1.,'pnl':pnl}
base=mem&covered[None,:]&np.isfinite(s60)&np.isfinite(s1)&np.isfinite(adr)&np.isfinite(R)&~jf&~junc
allmem=mem&np.isfinite(s60)&np.isfinite(R)&~jf&~junc
pop=np.isfinite(ret)&(ret>=2*s1); drp=np.isfinite(ret)&(ret<=-2*s1)
inwin=(since>=52)&(since<=62); wide=(since>=40)&(since<=70)
lv60=np.log(s60); ladr=np.log(adr)
TESTS={'N1 news pop':(react&pop,pop,lv60,None),'N1s news pop, EPS beat':(react&pop&pos_surp,pop,lv60,None),'N2 no-news pop':(pop&~near,pop,lv60,None),
       'D1 news drop':(react&drp,drp,lv60,None),'D2 no-news drop':(drp&~near,drp,lv60,None),
       'EW earnings window':(inwin,wide,lv60,None),'SB ADR20>=4% + window':(inwin&(adr>=.04),wide,ladr,adr>=.04)}
blk=np.arange(T)//20; out={}
for pname,lo_d,hi_d in (('2007-2019',20070103,20191231),('2020-2026',20200102,20261028)):
    rng=((dates>=lo_d)&(dates<=hi_d))[:,None]; el=base&rng
    bs=np.unique(blk[np.where(rng[:,0])[0]]); bp={b:i for i,b in enumerate(bs)}; NB=len(bs); dr=np.random.default_rng(20261220).integers(0,NB,size=(2000,NB))
    print('\n######## %s  eligible covered stock-days %d (%.1f%% of member stock-days)'%(pname,el.sum(),100*el.sum()/(allmem&rng).sum()))
    out[pname]={}
    for name,(flag,excl,lv,creq) in TESTS.items():
        ev=el&flag; Ev={m:[] for m in M}; Cv={m:[] for m in M}; et=[]; drop=0; nin=[]
        for t in np.where(ev.any(1))[0]:
            e=np.where(ev[t])[0]; cm=el[t]&~excl[t]
            if creq is not None: cm&=creq[t]
            ct=np.where(cm)[0]
            if len(ct)==0: drop+=len(e); continue
            d=np.abs(lv[t,e][:,None]-lv[t,ct][None,:]); od=np.argsort(d,1,kind='mergesort')[:,:5]
            for j,n in enumerate(e):
                sel=od[j][d[j,od[j]]<=0.25]
                if len(sel)==0: drop+=1; continue
                for m,X in M.items(): Ev[m].append(X[t,n]); Cv[m].append(X[t,ct[sel]].mean())
                et.append(t); nin.append(nxt_in[t,n])
        if len(et)<30: print('\n== %s: only %d matched events, skipped'%(name,len(et))); continue
        et=np.array(et); bb=np.array([bp[x] for x in blk[et]]); cnt=np.bincount(bb,minlength=NB).astype(float)
        print('\n== %s | events %d on %d dates, dropped %d | next earnings inside window: %.0f%%'%(name,len(et),len(np.unique(et)),drop,100*np.mean(nin)))
        res={'n':len(et),'dates':int(len(np.unique(et))),'dropped':drop,'next_in':float(np.mean(nin))}
        for m in M:
            e_,c_=np.array(Ev[m]),np.array(Cv[m]); df=e_-c_; x=np.bincount(bb,weights=df,minlength=NB)[dr].sum(1)/cnt[dr].sum(1)
            lo,hi=np.nanpercentile(x,[2.5,97.5]); res[m]=dict(event=e_.mean(),control=c_.mean(),diff=df.mean(),lo=lo,hi=hi,t=df.mean()/np.nanstd(x))
            print('   %-10s event %6.2f%%  control %6.2f%%  diff %+6.2f [%+.2f, %+.2f]'%(m,100*e_.mean(),100*c_.mean(),100*df.mean(),100*lo,100*hi)+('  t=%+.1f'%res[m]['t'] if m in('r10','pnl') else ''))
        out[pname][name]=res
json.dump(out,open(sys.argv[3],'w'),default=float)
