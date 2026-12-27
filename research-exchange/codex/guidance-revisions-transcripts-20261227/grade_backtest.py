import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED=271226


def load(root):
    files=sorted((root/"data/cache/grades").glob("*.parquet"))
    h=hashlib.sha256()
    f=[]
    for p in files:
        h.update(p.name.encode()+b"\0"+p.read_bytes())
        f.append(pd.read_parquet(p))
    g=pd.concat(f,ignore_index=True)
    g["date"]=pd.to_datetime(g.date).dt.normalize()
    g=g.drop_duplicates(["symbol","date","gradingCompany","action"])
    g=g[g.action.isin(["upgrade","downgrade","maintain"])].copy()
    symbols=sorted(set(g.symbol)|{"SPY"})
    sy={s:i for i,s in enumerate(symbols)}
    grouped=root/"outputs/pit_universe/2026-10-06/raw/grouped"
    files=sorted(p for p in grouped.glob("*.json.gz") if "2016-03-18"<=p.name[:10]<="2026-10-05")
    dates=pd.DatetimeIndex([p.name[:10] for p in files])
    op=np.full((len(dates),len(symbols)),np.nan)
    cl=op.copy(); v=op.copy()
    hp=hashlib.sha256()
    for i,p in enumerate(files):
        raw=p.read_bytes()
        hp.update(p.name.encode()+b"\0"+raw)
        d=json.loads(gzip.decompress(raw))
        for x in d["results"]:
            j=sy.get(x["T"])
            if j is not None:
                op[i,j]=x["o"];cl[i,j]=x["c"];v[i,j]=x["v"]
    assert np.isfinite(cl[:,sy["SPY"]]).all()
    return g,dates,symbols,sy,op,cl,v,{"grade_hash":h.hexdigest(),"price_hash":hp.hexdigest(),"grade_rows_dedup":len(g),"symbols":len(symbols)-1,"sessions":len(dates)}


def build(g,dates,sy,op,cl,v):
    dv=pd.DataFrame(cl*v).rolling(20).mean().to_numpy()
    vol=pd.DataFrame(cl).pct_change(fill_method=None).rolling(20).std().to_numpy()
    g["sig"]=dates.searchsorted(g.date,side="right")
    g["prev"]=dates.searchsorted(g.date,side="left")-1
    g=g[(g.sig>=21)&(g.sig+10<len(dates))&(g.date>=pd.Timestamp("2017-01-01"))]
    rows=[]; excluded=0
    for sym,allg in g.groupby("symbol"):
        j=sy[sym]
        hist={}
        for sig,x in allg.groupby("sig",sort=True):
            current={a:set(x.loc[x.action==a,"gradingCompany"].dropna()) for a in ["upgrade","downgrade","maintain"]}
            hist[sig]=current
            prev=int(x.prev.min());entry=sig+1
            if not all(np.isfinite([dv[prev,j],vol[prev,j],cl[prev,j],cl[sig,j]])) or cl[prev,j]<5 or dv[prev,j]<5e6 or vol[prev,j]<=0:
                excluded+=1;continue
            up=set().union(*(hist[k]["upgrade"] for k in range(sig-4,sig+1) if k in hist))
            down=set().union(*(hist[k]["downgrade"] for k in range(sig-4,sig+1) if k in hist))
            isup=bool(current["upgrade"] and not current["downgrade"])
            row=dict(symbol=sym,j=j,sig=int(sig),date=dates[sig],entry=int(entry),
                     ups5=len(up),single=int(isup),cluster=int(isup and len(up)>=2 and not down),
                     downgrade=int(bool(current["downgrade"] and not current["upgrade"])),
                     maintain=int(bool(current["maintain"] and not current["upgrade"] and not current["downgrade"])),
                     logvol=np.log(vol[prev,j]),logdv=np.log(dv[prev,j]),
                     reaction=cl[sig,j]/cl[prev,j]-1)
            rows.append(row)
    df=pd.DataFrame(rows)
    sp=sy["SPY"]
    # Match solely using data at/before the signal close, before attaching outcomes.
    peers=[]
    cols=["logvol","logdv","reaction"]
    for sig,x in df.groupby("sig",sort=True):
        control=x[x.maintain==1];pool=control[cols].to_numpy()
        if len(control)<2:
            for idx in x.index:peers.append((idx,[]))
            continue
        sd=np.std(pool,axis=0,ddof=1)
        sd=np.where(sd>0,sd,1.)
        for idx,r in x.iterrows():
            dist=np.abs((pool-r[cols].to_numpy(dtype=float))/sd)
            valid=np.all(dist<=.75,axis=1)&(control.j.to_numpy()!=r.j)
            inds=np.where(valid)[0]
            inds=inds[np.argsort(np.sum(dist[inds]**2,axis=1),kind="stable")[:5]]
            peers.append((idx,control.j.to_numpy()[inds].tolist()))
    mp=dict(peers)
    for hold in [7,10]:
        ex=df.entry.to_numpy()+hold-1; en=df.entry.to_numpy(); jj=df.j.to_numpy()
        buy=op[en,jj];sell=cl[ex,jj]
        df[f"entry_ok{hold}"]=np.isfinite(buy)&(buy>0)
        df[f"ret{hold}"]=np.where((buy>0)&(sell>0),sell/buy-1,np.nan)
        df[f"spy{hold}"]=cl[ex,sp]/op[en,sp]-1
        pr=[]
        for idx,a,b in zip(df.index,en,ex):
            js=mp[idx]
            if not js:pr.append(np.nan);continue
            rr=cl[b,js]/op[a,js]-1
            rr=rr[np.isfinite(rr)]
            pr.append(np.mean(rr) if len(rr) else np.nan)
        df[f"peer{hold}"]=pr
    return df,excluded


def summary(x,hold):
    r=x[f"ret{hold}"];s=x[f"spy{hold}"];p=x[f"peer{hold}"];valid=r.notna()
    y=x[valid]
    rr=r[valid];d2=rr-.002-s[valid];d1=(r-p)[valid & p.notna()]
    def ci(z):
        if len(z)==0:return [None,None]
        m=pd.DataFrame({"z":z,"date":x.loc[z.index,"date"]}).groupby(lambda i: x.loc[i,"date"].to_period("M")).z.agg(["sum","count"])
        idx=np.random.default_rng(SEED).integers(0,len(m),size=(2000,len(m)))
        draws=m["sum"].to_numpy()[idx].sum(1)/m["count"].to_numpy()[idx].sum(1)
        return np.quantile(draws,[.025,.975]).tolist()
    stress=r.copy()
    stress[(r.isna())&x[f"entry_ok{hold}"]]=-1
    return {"signals":len(x),"valid":int(valid.sum()),"no_entry":int((~x[f"entry_ok{hold}"]).sum()),
        "missing_exit":int(((~valid)&x[f"entry_ok{hold}"]).sum()),"net":float(rr.mean()-.002),
        "net50bp":float(rr.mean()-.005),"hit10":float((rr>=.10).mean()),"net_win_rate":float((rr>.002).mean()),
        "spy_excess":float(d2.mean()),"spy_ci":ci(d2),"peer_excess":float(d1.mean()),"peer_ci":ci(d1),
        "peer_coverage":float(d1.size/max(1,len(rr))),"missing_exit_loss_stress_net":float(stress.mean()-.002),
        "symbols":int(y.symbol.nunique())}


def portfolio(df,mode,dates,op,cl,sy,side_cost):
    first=int(dates.searchsorted(pd.Timestamp("2017-01-01")))
    # End at last potential exit from observed data, not beyond the source period.
    picks=df[df[mode]==1].sort_values(["entry","ups5","symbol"],ascending=[True,False,True])
    by={int(i):x for i,x in picks.groupby("entry")}
    end=int(df.entry.max()+9)
    cash=1.; pos={}; ledger=[]; closed=0; skipped=0; missing=0
    last=np.full(cl.shape[1],np.nan); last[np.isfinite(cl[first-1])]=cl[first-1][np.isfinite(cl[first-1])]
    for i in range(first,end+1):
        mark=np.where(np.isfinite(op[i]),op[i],last)
        nav=cash+sum(n*mark[j] for j,(n,_) in pos.items())
        if i in by:
            for r in by[i].itertuples():
                j=r.j
                if len(pos)>=10 or j in pos or not np.isfinite(op[i,j]) or cash<=0:
                    skipped+=1;continue
                budget=min(nav*.10,cash)
                qty=budget/(op[i,j]*(1+side_cost))
                cash-=budget;pos[j]=(qty,i+9)
        for j,(qty,ex) in list(pos.items()):
            if i==ex:
                if not np.isfinite(cl[i,j]):
                    missing+=1; proceeds=0.
                else:proceeds=qty*cl[i,j]*(1-side_cost)
                cash+=proceeds;del pos[j];closed+=1
        last=np.where(np.isfinite(cl[i]),cl[i],last)
        nav=cash+sum(n*last[j] for j,(n,_) in pos.items())
        ledger.append((dates[i],nav,len(pos)))
    a=pd.DataFrame(ledger,columns=["date","nav","positions"]).set_index("date")
    def stat(x,prev):
        w=x.nav.to_numpy()/prev;ret=x.nav.pct_change();ret.iloc[0]=w[0]-1
        return {"cagr":float(w[-1]**(252/len(x))-1),"dd":float((w/np.maximum.accumulate(np.r_[1.,w])[1:]-1).min()),"sharpe":float(ret.mean()/ret.std()*np.sqrt(252)) if ret.std()>0 else 0.,"avg_positions":float(x.positions.mean())}
    h1=a[a.index.year<=2021];h2=a[a.index.year>=2022]
    return {"closed":closed,"skipped":skipped,"exit_missing_zero":missing,"all":stat(a,1.),"2017-21":stat(h1,1.),"2022-26":stat(h2,float(h1.nav.iloc[-1])),"spy_cagr":float((cl[end,sy["SPY"]]/(op[first,sy["SPY"]]*(1+side_cost)))**(252/len(a))-1),"first":str(dates[first].date()),"end":str(dates[end].date())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mas-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    g,dates,symbols,sy,op,cl,v,prov=load(a.mas_root)
    df,excluded=build(g,dates,sy,op,cl,v)
    out={"provenance":prov,"liquidity_feature_excluded":excluded,"eligible_signal_days":len(df),"results":{},"portfolio":{}}
    masks={"all":np.ones(len(df),bool),"2017-21":df.date.dt.year<=2021,"2022-26":df.date.dt.year>=2022}
    for y in range(2017,2027):masks[str(y)]=df.date.dt.year==y
    for hold in [7,10]:
        out["results"][str(hold)]={}
        for mode in ["single","cluster","downgrade","maintain"]:
            x=df[df[mode]==1]
            out["results"][str(hold)][mode]={k:summary(x.loc[x.index.intersection(df[mask].index)],hold) for k,mask in masks.items() if len(x.loc[x.index.intersection(df[mask].index)])>0}
    for mode in ["single","cluster"]:
        out["portfolio"][mode]={str(c):portfolio(df,mode,dates,op,cl,sy,c) for c in [.001,.0025]}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=="__main__":main()
