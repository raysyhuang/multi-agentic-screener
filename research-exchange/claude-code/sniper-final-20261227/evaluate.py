"""Stage 2: the single outcome run for RULES.md. Usage: evaluate.py ARCHIVE OUT RESULT.json"""
import sys,json; from pathlib import Path; from datetime import date,timedelta
import numpy as np,pandas as pd
ARC,OUT,RES=map(Path,sys.argv[1:4]); sys.path.insert(0,str(ARC)); from src.backtest.exit_engine import ExitBar,ExitParams,walk_exit
z=np.load(OUT/"panel.npz"); A=z["A"]; ds=z["dates"]; s=np.load(OUT/"signals.npz",allow_pickle=True); pool,reg,names=s["pool"],s["reg"],s["names"]; seg,atr,atrp,cl=s["seg"],s["atr"],s["atrp"],s["close"]
D=[date.fromisoformat(x) for x in ds]; nd=len(ds); spy=list(names).index("SPY"); O,H,L,C=A[0],A[1],A[2],A[3]; dvol=A[3]*A[4]; cache={}
def trade(k,i,cost=.001):
    key=(k,i,cost)
    if key in cache: return cache[key]
    out=None
    if k+8<=nd and not np.isnan(O[k+1,i]) and seg[k+1,i]==seg[k,i]:
        e=O[k+1,i]*(1+cost); a=atr[k,i]; bull=reg[k]=="bull"; days=[j for j in range(k+1,min(nd,k+31)) if not np.isnan(C[j,i]) and seg[j,i]==seg[k,i]][:7]
        x=walk_exit([ExitBar(D[j],O[j,i],H[j,i],L[j,i],C[j,i]) for j in days],e,ExitParams(stop=e-(2.5 if bull else .8)*a,target=cl[k,i]+(3 if bull else 2.25)*a,max_hold=7,slippage=cost,trail_activate_pct=.5,trail_distance_pct=.3,time_stop_days=1,time_stop_eligible=True,gap_through=True,check_entry_bar=True))
        if x.exited: out=(x.pnl_pct,days[x.exit_index],x.exit_reason,x.exit_price)
        else: j=days[-1]; p=C[j,i]*(1-cost); out=((p/e-1)*100,j,"trading_ended",p)
    cache[key]=out; return out
rng=np.random.default_rng(20261227)
def boot(df,cols,q=(1.25,98.75)):
    g=df.groupby(df.date.str[:7])[cols].agg(["sum"]).values; n=df.groupby(df.date.str[:7]).size().values; w=rng.multinomial(len(n),np.ones(len(n))/len(n),10000); m=(w@g)/(w@n)[:,None]
    return {c:[round(float(v),3) for v in np.percentile(m[:,j],q)] for j,c in enumerate(cols)}
def sharpe(r): return float(np.mean(r)/np.std(r,ddof=1)*252**.5)
R={}
for arm in("live","design"):
    sc=s["score_"+arm]; Q=pool&(sc>=70); T=[]; last={}; skipped=0
    for k in np.flatnonzero(Q.any(1)):
        ctl=np.flatnonzero(pool[k]&~(sc[k]>=70))
        for i in np.flatnonzero(Q[k]):
            if i in last and ((D[k]-last[i][0]).days<=5 or last[i][1]>k): continue
            t=trade(k,i)
            if t is None: skipped+=1; continue
            last[i]=(D[k],t[1]); near=ctl[np.argsort(abs(np.log(atrp[k,ctl]/atrp[k,i])),kind="stable")]; cs=[]; c25=[]
            for c in near:
                u=trade(k,c)
                if u: cs.append(u[0]); c25.append(trade(k,c,.0025)[0])
                if len(cs)==20: break
            t25=trade(k,i,.0025)[0]
            T.append(dict(date=ds[k],ticker=str(names[i]),regime=str(reg[k]),score=float(sc[k,i]),atrp=float(atrp[k,i]),net=t[0],reason=t[2],hold=t[1]-k,ctl=np.mean(cs) if cs else np.nan,nctl=len(cs),spy=(C[t[1],spy]/O[k+1,spy]-1)*100,net25=t25,ctl25=np.mean(c25) if cs else np.nan))
    df=pd.DataFrame(T); noc=int(df.ctl.isna().sum()); df["excess"]=df.net-df.ctl; df["ex25"]=df.net25-df.ctl25; df["vs_spy"]=df.net-df.spy; df.to_csv(OUT/f"trades_{arm}.csv",index=False); d=df.dropna(subset=["excess"])
    def summ(x): return dict(n=len(x),win=round(float((x.net>0).mean()*100),1),net=round(float(x.net.mean()),3),median=round(float(x.net.median()),3),control=round(float(x.ctl.mean()),3),excess=round(float(x.excess.mean()),3),spy=round(float(x.spy.mean()),3))
    half={"2017-2021":d[d.date<"2022"],"2022-2026":d[d.date>="2022"]}; top=d.drop(d.net.nlargest(10).index)
    # book
    eq=1.; cash=1.; pos=[]; sel={}; curve=[]; nb=0
    pend=[]
    for k in range(nd-1):
        for p in pend: p["sh"]=eq/3/p["e"]; cash-=p["sh"]*p["e"]; pos.append(p); nb+=1
        pend=[]; keep=[]
        for p in pos:
            if p["x"]==k: cash+=p["sh"]*p["xp"]
            else:
                if not np.isnan(C[k,p["i"]]): p["m"]=C[k,p["i"]]
                keep.append(p)
        pos=keep; eq=cash+sum(p["sh"]*p["m"] for p in pos); curve.append(eq); free=3-len(pos)
        if free>0 and Q[k].any():
            c=[i for i in np.flatnonzero(Q[k]) if not(i in sel and (D[k]-sel[i]).days<=5)]; c.sort(key=lambda i:(-sc[k,i],-dvol[k,i])); acc=[]
            for i in c[:10]:
                def rr(j): x=C[max(0,k-20):k+1,j]; return x[1:]/x[:-1]-1
                ok=True
                for a in acc:
                    m=~np.isnan(rr(i))&~np.isnan(rr(a))
                    if m.sum()>=10 and abs(np.corrcoef(rr(i)[m],rr(a)[m])[0,1])>.75: ok=False;break
                if ok: acc.append(i)
            for i in acc[:free]:
                t=trade(k,i)
                if t: sel[i]=D[k]; pend.append(dict(i=i,e=O[k+1,i]*1.001,x=t[1],xp=t[3],m=O[k+1,i]))
    k0=int(np.flatnonzero(ds>="2017-01-03")[0]); cu=np.array(curve)[k0:]; sp=C[k0:nd-1,spy]; r1,r2=cu[1:]/cu[:-1]-1,sp[1:]/sp[:-1]-1; yr=len(r1)/252
    bk=dict(trades=nb,total=round((cu[-1]/cu[0]-1)*100,1),cagr=round(((cu[-1]/cu[0])**(1/yr)-1)*100,2),sharpe=round(sharpe(r1),2),maxdd=round(float((cu/np.maximum.accumulate(cu)-1).min()*100),1),spy_cagr=round(((sp[-1]/sp[0])**(1/yr)-1)*100,2),spy_sharpe=round(sharpe(r2),2),spy_maxdd=round(float((sp/np.maximum.accumulate(sp)-1).min()*100),1))
    ci=boot(d,["net","excess","vs_spy"]); a=summ(d); h={n:summ(x) for n,x in half.items()}
    chk={"1_trades":len(d)>=300,"2_edge":a["net"]>0 and a["excess"]>=.25 and ci["excess"][0]>0,"3_halves":all(x["net"]>0 and x["excess"]>0 for x in h.values()),"4_beats_spy":a["net"]>a["spy"],"5_no_top10":top.net.mean()>0 and top.excess.mean()>0,"6_book":bk["total"]>0 and bk["sharpe"]>bk["spy_sharpe"]}
    out=d[abs(d.net)>50][["date","ticker","net","reason"]].to_dict("records")
    R[arm]=dict(verdict="PASS" if all(chk.values()) else "FAIL",checks={k:bool(v) for k,v in chk.items()},all=a,ci975=ci,halves=h,regime={n:summ(x) for n,x in d.groupby("regime")},without_top10=dict(net=round(float(top.net.mean()),3),excess=round(float(top.excess.mean()),3)),cost25=dict(net=round(float(d.net25.mean()),3),excess=round(float(d.ex25.mean()),3)),by_year={n:summ(x) for n,x in d.groupby(d.date.str[:4])},reasons={n:[len(x),round(float(x.net.mean()),2)] for n,x in d.groupby("reason")},avg_win=round(float(d.net[d.net>0].mean()),2),avg_loss=round(float(d.net[d.net<=0].mean()),2),mean_hold=round(float(d.hold.mean()),2),book=bk,no_control=noc,no_entry=skipped,over50=out)
json.dump(R,open(RES,"w"),indent=1); print(json.dumps(R,indent=1))
