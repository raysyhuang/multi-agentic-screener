import sys,json,math,numpy as np,pandas as pd
ADJ,DIV,EU,OUT=sys.argv[1:5]
def rule(c,tgt=.15,lb=20,band=.10):
    v=pd.Series(np.log(c)).diff().rolling(lb).std().values*252**.5; w=np.ones(len(c)); cur=1.
    for t in range(len(c)):
        if np.isfinite(v[t]):
            g=min(1,tgt/v[t])
            if abs(g-cur)>band: cur=g
        w[t]=cur
    return w
def trend(c): m=pd.Series(c).rolling(200).mean().values; return np.where(np.isfinite(m)&(c<=m),0.,1.)
def run(o,c,w,s0,D=None,cost=.0005,rebal=False):
    T=len(c); D=np.zeros(T) if D is None else D; out=np.zeros(T); prev=0
    for t in range(s0,T):
        if o is None: on,day,tg,tp=0,c[t]/c[t-1]-1,w[t-2],w[t-3]      # decided t-2 close, traded t-1 close
        else: on,day,tg,tp=(o[t]+D[t])/c[t-1]-1,c[t]/o[t]-1,w[t-1],w[t-2]
        eq=1+prev*on; hold=prev*(1+on)/eq; new=tg if (tg!=tp or t==s0 or rebal) else hold
        e=eq*(1-cost*abs(new-hold)); out[t]=e*(1+new*day)-1; prev=new*(1+day)/(1+new*day)
    return out[s0:]
def st(x): e=np.cumprod(1+x); return {'cagr':round(100*(e[-1]**(252/len(x))-1),1),'sharpe':round(x.mean()/x.std()*252**.5,2),'mdd':round(100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min(),1)}
R={}
import arch.data.nasdaq as nq, arch.data.sp500 as sp
S={}
for nm,m in (('NasdaqComp_1999-2006',nq),('SP500_1999-2006',sp)):
    d=m.load().loc['1999':'2006']; S[nm]=(d['Open'].values.astype(float),d['Close'].values.astype(float)); print(nm,d.index[0].date(),d.index[-1].date(),len(d),'open==prev close share',round(float(np.mean(np.isclose(d.Open.values[1:],d.Close.values[:-1]))),2))
eu=pd.read_csv(EU)
for k in ('DAX','SMI','CAC','FTSE'): S[k+'_1991-1998']=(None,eu[k].values.astype(float))
for nm,(o,c) in S.items():
    a={k:st(run(o,c,w,200)) for k,w in (('hold',np.ones(len(c))),('vol15',rule(c)),('trend200',trend(c)))}
    for k in ('vol15','trend200'): a[k]['pass']=bool(a[k]['sharpe']>a['hold']['sharpe'] and a[k]['mdd']>a['hold']['mdd'])
    R[nm]=a; print(nm,json.dumps(a))
def ld(t):
    d=pd.read_csv(f'{ADJ}/{t}.csv'); d=d[d.t.notna()]; ix=pd.DatetimeIndex(pd.to_datetime(d.t.astype('int64'),unit='ms').dt.normalize().values); return pd.DataFrame({'o':d.o.values.astype(float),'c':d.c.values.astype(float)},index=ix)
a,b=ld('QQQQ'),ld('QQQ'); q=pd.concat([a[~a.index.isin(b.index)],b]).sort_index(); q=q[~q.index.duplicated(keep='last')]; q=q[(q.index>='2006-01-01')&(q.index<='2026-11-12')]
dv=pd.read_csv(DIV); D=dv.groupby(pd.to_datetime(dv.ex_dividend_date)).cash_amount.sum().reindex(q.index).fillna(0).values
o,c=q.o.values,q.c.values; s0=int(np.argmax(q.index>='2007-01-01')); H=run(o,c,np.ones(len(c)),s0,D)
R['sens']={}
for tg in (.10,.12,.15,.20,.25):
    for lb in (10,20,40,60): R['sens'][f'{tg}/{lb}']=st(run(o,c,rule(c,tg,lb),s0,D))
print('hold',st(H)); print(pd.DataFrame(R['sens']).T.to_string())
w=rule(c); V=run(o,c,w,s0,D); avg=float(w[s0:].mean()); K=run(o,c,np.full(len(c),avg),s0,D,rebal=True); print('avg exposure',round(avg,3),'rule',st(V),'constant',st(K))
rng=np.random.default_rng(5); n=len(H); nb=n//20; f=lambda x:x.mean(1)/x.std(1)*252**.5
ix=(rng.integers(0,n-20,(5000,nb))[...,None]+np.arange(20)).reshape(5000,-1); d=f(V[ix])-f(H[ix]); R['sharpe_diff']={'est':round(st(V)['sharpe']-st(H)['sharpe'],2),'ci':[round(x,2) for x in np.quantile(d,[.025,.975])],'p_gt0':round(float((d>0).mean()),3)}
lg=lambda x:np.log1p(x[ix]).mean(1)*252*100
x=lg(V)-lg(K); R['vs_constant_exposure']={'avg_exposure':round(avg,3),'rule':st(V),'constant':st(K),'log_ret_diff_pp_ci':[round(float(y),2) for y in np.quantile(x,[.025,.5,.975])]}
R['forecast_accuracy']={}
lr=np.r_[np.nan,np.diff(np.log(c))]; pv=pd.Series(lr).rolling(20).std().values; fv=pd.Series(lr[::-1]).rolling(10).std().values[::-1]; fv=np.r_[fv[1:],np.nan]; fr=np.r_[np.log(c[10:]/c[:-10]),np.full(10,np.nan)]; pr=np.r_[np.full(10,np.nan),np.log(c[10:]/c[:-10])]
R['forecast_accuracy']={'past20d_vol_vs_next10d_vol_corr':round(float(pd.Series(pv).corr(pd.Series(fv))),2),'past10d_ret_vs_next10d_ret_corr':round(float(pd.Series(pr).corr(pd.Series(fr))),2)}
R['tail']={k:{'worst_10d':round(100*pd.Series(np.log1p(x)).rolling(10).sum().pipe(np.expm1).min(),1),'days_below_-3pct':int((x<-.03).sum())} for k,x in (('hold',H),('vol15',V))}
for k in ('sharpe_diff','vs_constant_exposure','forecast_accuracy','tail'): print(k,json.dumps(R[k]))
json.dump(R,open(OUT+'/e5.json','w'),indent=1)
