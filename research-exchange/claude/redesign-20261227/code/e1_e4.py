import sys, json, math
import numpy as np, pandas as pd
PANEL, VIXCSV, ADJ, DIV, OUT = sys.argv[1:6]
z=np.load(PANEL); dates,keys=z['dates'],z['keys']
o,h,l,c,v=[z[k].copy() for k in 'ohlcv']; mem,junc=z['member'],z['junction']; T,N=c.shape
i6=int(np.where(dates==20070613)[0][0])
for k in ['BBBY','IDXX','NTES','SGEN','SIAL','SIRI','XLNX']:
    n=int(np.where(keys==k)[0][0])
    for m in (o,h,l,c,v): m[i6,n]=np.nan
dt=pd.to_datetime(dates.astype(str)); yr=dt.year.values
vx=pd.read_csv(VIXCSV,parse_dates=['DATE']).set_index('DATE')['CLOSE'].reindex(dt).values
lr=np.full((T,N),np.nan); lr[1:]=np.log(c[1:]/c[:-1]); lr[junc]=np.nan
sig=pd.DataFrame(lr).rolling(60,min_periods=55).std().values
def lag(x,k): y=np.full_like(x,np.nan); y[k:]=x[:-k]; return y
sig5=lag(sig,5); r5=c/lag(c,5)-1; zz=r5/(sig5*math.sqrt(5))
jr=np.zeros((T,N),bool)
for k in range(5): jr[k:]|=junc[:T-k] if k else junc
ok=mem&np.isfinite(sig)&np.isfinite(sig5)&np.isfinite(r5)&~jr&(yr>=2007)[:,None]
ok[T-10:]=False
# QQQ
def ld(t):
    d=pd.read_csv(f'{ADJ}/{t}.csv'); d=d[d.t.notna()]; ix=pd.to_datetime(d.t.astype('int64'),unit='ms').dt.normalize()
    return pd.DataFrame({'o':d.o.values.astype(float),'c':d.c.values.astype(float)},index=pd.DatetimeIndex(ix.values))
a,b=ld('QQQQ'),ld('QQQ'); q=pd.concat([a[~a.index.isin(b.index)],b]).sort_index(); q=q[~q.index.duplicated(keep='last')].reindex(dt)
qo,qc=q.o.values,q.c.values
print('QQQ missing',int(np.isnan(qc).sum()),'worst/best day',np.nanmin(qc[1:]/qc[:-1]-1),np.nanmax(qc[1:]/qc[:-1]-1))
COST=.0020
def tr(t,n):
    e=o[t+1,n]
    if not np.isfinite(e) or junc[t+1:t+11,n].any(): return np.nan
    w=c[t+1:t+11,n]; w=w[np.isfinite(w)]
    return w[-1]/e-1-COST if len(w) else np.nan
# episodes
ep=np.full(T,-1); cur=-1; calm=99
for t in range(T):
    if np.isnan(vx[t]): 
        ep[t]=cur if calm<20 else -1; continue
    if vx[t]>=25:
        if calm>=20: cur+=1
        calm=0
    else: calm+=1
    ep[t]=cur if calm<20 else -1
def ledger(stress):
    busy=np.full(N,-1); R=[]
    for t in range(T-11):
        if np.isnan(vx[t]) or (vx[t]>=25)!=stress: continue
        w=ok[t]&(zz[t]<=-2.5); non=np.where(ok[t]&~w)[0]
        for n in np.where(w)[0]:
            if busy[n]>t: continue
            r=tr(t,n)
            if np.isnan(r): continue
            busy[n]=t+10
            d=np.abs(np.log(sig[t,non]/sig[t,n])); j=non[np.lexsort((keys[non],d))]; j=j[np.sort(d,kind='stable')<=.25][:5]
            cr=[x for x in (tr(t,m) for m in j) if np.isfinite(x)]
            R.append((t,dates[t],yr[t],ep[t],keys[n],zz[t,n],r,np.mean(cr) if cr else np.nan,qc[t+10]/qo[t+1]-1))
    return pd.DataFrame(R,columns='t date year ep tk z net ctl qqq'.split())
rng=np.random.default_rng(20261227); res={}
def ci(x,g):
    u,ix=np.unique(g,return_inverse=True); s=np.bincount(ix,x); k=np.bincount(ix); D=rng.integers(0,len(u),(5000,len(u)))
    m=s[D].sum(1)/k[D].sum(1); return [round(100*y,2) for y in (x.mean(),*np.quantile(m,[.025,.975]))]
for nm,st in (('stress',True),('calm',False)):
    L=ledger(st); M=L.dropna(subset=['ctl']); g=(lambda d:d.ep) if st else (lambda d:d.t//20)
    if st: LS=L; L.to_csv(OUT+'/e1_trades.csv',index=False)
    r={'n':len(L),'dates':int(L.t.nunique()),'episodes':int(L.ep.nunique()) if st else None,'net':ci(L.net.values,g(L).values),'vs_ctl':ci((M.net-M.ctl).values,g(M).values),
       'vs_qqq':ci((L.net-L.qqq).values,g(L).values),'win':round(100*(L.net>0).mean(),1),'median':round(100*L.net.median(),2),'worst':round(100*L.net.min(),1)}
    for a1,b1 in ((2007,2016),(2017,2026)):
        s=L[L.year.between(a1,b1)]; m=s.dropna(subset=['ctl']); r[f'{a1}-{b1}']={'n':len(s),'net':ci(s.net.values,g(s).values),'vs_ctl':ci((m.net-m.ctl).values,g(m).values),'vs_qqq':ci((s.net-s.qqq).values,g(s).values)}
    res['E1_'+nm]=r; print(nm,json.dumps(r))
y=LS.assign(ex=LS.net-LS.ctl,xq=LS.net-LS.qqq).groupby('year')[['net','ex','xq']].mean().mul(100).round(2); y['n']=LS.groupby('year').size(); print(y.to_string())
e=LS.assign(ex=LS.net-LS.ctl).groupby('ep').agg(n=('net','size'),start=('date','min'),net=('net','mean'),ex=('ex','mean')); print('episodes positive net/ex:',(e.net>0).sum(),(e.ex>0).sum(),'of',len(e)); print(e.assign(net=e.net*100,ex=e.ex*100).round(2).to_string())
res['episodes']={'n':len(e),'net_pos':int((e.net>0).sum()),'ex_pos':int((e.ex>0).sum()),'max_share':round(e.n.max()/e.n.sum(),2)}
# E3
dv=pd.read_csv(DIV); print(dv.columns.tolist(),len(dv)); dc=[x for x in dv.columns if 'ex' in x.lower()][0]; ac=[x for x in dv.columns if 'amount' in x.lower()][0]
D=dv.groupby(pd.to_datetime(dv[dc]))[ac].sum().reindex(dt).fillna(0).values
print('div per year',pd.Series(D).groupby(yr).sum().round(2).to_dict())
s0=int(np.argmax(yr>=2007)); qr=np.r_[np.nan,(qc[1:]+D[1:])/qc[:-1]-1]
qlog=np.r_[np.nan,np.log(qc[1:]/qc[:-1])]; v20=pd.Series(qlog).rolling(20).std().values*math.sqrt(252); ma=pd.Series(qc).rolling(200).mean().values
def run(w,cost=.0005):
    """w[t]=target decided at close t, traded at open t+1. returns daily net returns"""
    out=np.zeros(T); prev=0; tov=0
    for t in range(s0,T):
        tgt=w[t-1]; on=(qo[t]+D[t])/qc[t-1]-1; day=qc[t]/qo[t]-1
        eq=1+prev*on; hold=prev*(1+on)/eq
        if tgt!=w[t-2] or t==s0: x=abs(tgt-hold); new=tgt
        else: x=0; new=hold
        eq*=1-cost*x; tov+=x; eq2=eq*(1+new*day); prev=new*(1+day)/(1+new*day); out[t]=eq2-1
    return out,tov
wb=np.ones(T); wt=np.where(np.isfinite(ma)&(qc>ma),1.,0.); wt[np.isnan(ma)]=1.
wv=np.ones(T); cur=1.
for t in range(T):
    if np.isfinite(v20[t]):
        g=min(1,.15/v20[t])
        if abs(g-cur)>.10: cur=g
    wv[t]=cur
def stat(r,m):
    x=r[m]; eq=np.cumprod(1+x); n=len(x)/252; yy=pd.Series(1+x).groupby(yr[m]).prod()-1
    return {'cagr':round(100*(eq[-1]**(1/n)-1),1),'vol':round(100*x.std()*252**.5,1),'sharpe':round(x.mean()/x.std()*252**.5,2),'mdd':round(100*(eq/np.maximum.accumulate(np.r_[1,eq])[1:]-1).min(),1),'worst_year':round(100*yy.min(),1),'neg_years':int((yy<0).sum())}
P={}; tv={}
for nm,w in (('hold',wb),('trend200',wt),('vol15',wv)): P[nm],tv[nm]=run(w)
# E4 sleeve: daily MTM, 10 slots
def sleeve():
    eq=1.; pos=[]; out=np.zeros(T); inv=np.zeros(T)
    S={t:g.sort_values('z') for t,g in LS.groupby('t')}; cash=1.
    for t in range(s0,T):
        start=eq; 
        for _,x in (S[t-1].iterrows() if t-1 in S else []):
            if len(pos)>=10: break
            n=int(np.where(keys==x.tk)[0][0]); a=min(cash,.1*eq); 
            if a<=1e-9: break
            cash-=a; pos.append([n,a*(1-COST/2)/o[t,n],t+9,o[t,n]])
        val=0; keep=[]
        for p in pos:
            if np.isfinite(c[t,p[0]]): p[3]=c[t,p[0]]
            m=p[1]*p[3]
            if t>=p[2]: cash+=m*(1-COST/2)
            else: keep.append(p); val+=m
        pos=keep; eq=cash+val; out[t]=eq/start-1; inv[t]=val/eq
    return out,inv
P['washout'],inv=sleeve(); P['80vol15_20washout']=.8*P['vol15']+.2*P['washout']; P['80vol15_only']=.8*P['vol15']
A=yr>=2007
for nm,r in P.items():
    res['P_'+nm]={'all':stat(r,A),'2007-2016':stat(r,A&(yr<=2016)),'2017-2026':stat(r,yr>=2017)}
    if nm in tv: res['P_'+nm]['turnover_per_year']=round(tv[nm]/(A.sum()/252),2)
    print(nm,json.dumps(res['P_'+nm]))
res['washout_time_invested']=round(float((inv[A]>0).mean()),3); res['washout_avg_exposure']=round(float(inv[A].mean()),3)
res['corr_washout_vol15']=round(float(np.corrcoef(P['washout'][A],P['vol15'][A])[0,1]),2); print(res['washout_time_invested'],res['washout_avg_exposure'],res['corr_washout_vol15'])
json.dump(res,open(OUT+'/e1_e4.json','w'),indent=1)
