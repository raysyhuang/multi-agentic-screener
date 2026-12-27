import sys, json, math, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as G
from sklearn.linear_model import Ridge
PANEL,VIXCSV,OUT=sys.argv[1:4]
z=np.load(PANEL); dates,keys=z['dates'],z['keys']; o,h,l,c,v=[z[k].copy() for k in 'ohlcv']; mem,junc=z['member'],z['junction']; T,N=c.shape
i6=int(np.where(dates==20070613)[0][0])
for k in ['BBBY','IDXX','NTES','SGEN','SIAL','SIRI','XLNX']:
    n=int(np.where(keys==k)[0][0])
    for m in (o,h,l,c,v): m[i6,n]=np.nan
yr=dates//10000
def lag(x,k): y=np.full_like(x,np.nan); y[k:]=x[:-k]; return y
def fwd(x,k): y=np.full_like(x,np.nan); y[:-k]=x[k:]; return y
df=pd.DataFrame; r=c/lag(c,1)-1; r[junc]=np.nan; lr=np.log1p(r)
roll=lambda x,k,m,f: getattr(df(x).rolling(k,min_periods=m),f)().values
s20=roll(lr,20,18,'std'); s60=roll(lr,60,55,'std')
F={'r1':r,'r5':c/lag(c,5)-1,'r21':c/lag(c,21)-1,'r63':c/lag(c,63)-1,'r126':c/lag(c,126)-1,'r252x21':lag(c,21)/lag(c,252)-1,
 's20':s20,'s60':s60,'adr':roll((h-l)/c,20,18,'mean'),'hi':c/roll(c,252,200,'max')-1,'lo':c/roll(c,252,200,'min')-1,
 'vr':roll(v,5,4,'mean')/roll(v,60,50,'mean'),'mx':roll(r,21,18,'max'),'z5':(c/lag(c,5)-1)/(s60*5**.5),'gap':o/lag(c,1)-1}
jw=np.zeros((T,N),bool)
for k in range(1,11): jw[:-k]|=junc[k:]
last=np.full((T,N),np.nan)
for k in range(1,11): ck=fwd(c,k); last=np.where(np.isfinite(ck),ck,last)
ret=last/fwd(o,1)-1; rv=np.sqrt(sum(np.nan_to_num(fwd(lr,k))**2 for k in range(1,11)))
ok=mem&np.isfinite(ret)&np.isfinite(s60)&np.isfinite(F['r126'])&~jw&(yr>=2007)[:,None]; ok[T-10:]=False
rk=lambda x: df(np.where(ok,x,np.nan)).rank(axis=1,pct=True).values-.5
X=np.stack([rk(a) for a in F.values()],-1)
vx=pd.read_csv(VIXCSV); vm=dict(zip(vx.DATE.str.replace('-','').astype(int),vx.CLOSE)); vv=np.array([vm.get(int(d),np.nan) for d in dates]); vv=pd.Series(vv).ffill().values
# market state enters as raw level plus an interaction with recent reversal, so linear and tree models can both condition on it
extra=np.stack([np.repeat(vv[:,None],N,1)/20-1, X[...,1]*(vv[:,None]/20-1)],-1); X=np.nan_to_num(np.concatenate([X,extra],-1))
Y={'return':rk(ret),'vol':rk(rv)}; rng=np.random.default_rng(1); res={}
tt=np.arange(T)
for tn,y in Y.items():
    preds={m:np.full((T,N),np.nan) for m in ('ridge','gbm')}
    for Yr in range(2012,2027):
        te=np.where(yr==Yr)[0]; a=te[0]; trn=ok.copy(); trn[a-10:]=False; tst=ok.copy(); tst[yr!=Yr]=False
        for m,mod in (('ridge',Ridge(alpha=1.)),('gbm',G(random_state=0))): preds[m][tst]=mod.fit(X[trn],y[trn]).predict(X[tst])
    if tn=='vol': preds['just_60d_vol']=np.where(ok&(yr>=2012)[:,None],s60,np.nan)
    if tn=='return': preds['just_12_1_momentum']=np.where(ok&(yr>=2012)[:,None],F['r252x21'],np.nan)
    for m,p in preds.items():
        ic=np.array([pd.Series(p[t]).corr(pd.Series(y[t]),method='spearman') if np.isfinite(p[t]).sum()>20 else np.nan for t in tt]); g=np.isfinite(ic); b=tt[g]//20; u,ix=np.unique(b,return_inverse=True)
        S=np.bincount(ix,ic[g]); K=np.bincount(ix); D=rng.integers(0,len(u),(3000,len(u))); q=np.quantile(S[D].sum(1)/K[D].sum(1),[.025,.975])
        by=pd.Series(ic[g]).groupby(yr[g]).mean(); d={'IC':round(ic[g].mean(),3),'ci':[round(x,3) for x in q],'years_pos':f'{int((by>0).sum())}/{len(by)}','by_year':by.round(3).to_dict()}
        if tn=='return':
            cg=[];xs=[]
            for off in range(10):
                R=[];E=[];ti=[]
                for t in range(int(np.where(yr>=2012)[0][0])+off,T-11,10):
                    e=np.where(np.isfinite(p[t]))[0]
                    if len(e)<20: continue
                    top=e[np.argsort(-p[t,e])[:10]]; R.append(ret[t,top].mean()-.002); E.append(ret[t,e].mean()); ti.append(yr[t])
                R,E,ti=map(np.array,(R,E,ti)); n=len(R)/25.2; cg.append(((1+R).prod()**(1/n)-1,(1+E).prod()**(1/n)-1)); xs.append([(R-E)[ti<=2018].mean(),(R-E)[ti>2018].mean()])
            cg=np.array(cg)*100; d['top10_net_cagr_median_and_range']=[round(x,1) for x in (np.median(cg[:,0]),cg[:,0].min(),cg[:,0].max())]; d['universe_cagr_median']=round(np.median(cg[:,1]),1); d['excess_per_10d_pct_2012-18_vs_2019-26']=(np.array(xs).mean(0)*100).round(2).tolist()
        res[f'{tn}:{m}']=d; print(tn,m,json.dumps(d),flush=True)
json.dump(res,open(OUT+'/e2.json','w'),indent=1)
