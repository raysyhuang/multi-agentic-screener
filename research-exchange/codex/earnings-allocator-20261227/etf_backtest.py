"""Separate price-only allocation diagnostic; see ETF_SPEC.md."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = ["QQQ","GLD","IEF"]


def load(folder):
    rows=[]
    h=hashlib.sha256()
    for f in sorted(folder.glob("*.json.gz")):
        if not ("2016-03-18" <= f.name[:10] <= "2026-10-05"):
            continue
        raw=f.read_bytes()
        h.update(f.name.encode()+b"\0"+raw)
        data=json.loads(gzip.decompress(raw))
        entries={x["T"]:x for x in data["results"] if x["T"] in NAMES}
        if set(entries)!=set(NAMES):
            raise ValueError(f"Missing ETF in {f.name}: {entries.keys()}")
        rows.append([pd.Timestamp(f.name[:10]), *[entries[t][k] for k in ["o","c"] for t in NAMES]])
    d=pd.DataFrame(rows,columns=["date",*[f"{k}_{t}" for k in ["open","close"] for t in NAMES]]).set_index("date")
    if d.index.has_duplicates or (d<=0).any().any():
        raise ValueError("Invalid bars")
    return d,h.hexdigest()


def simulate(d,mode,cost):
    op=d[[f"open_{x}" for x in NAMES]].to_numpy()
    cl=d[[f"close_{x}" for x in NAMES]].to_numpy()
    vol=pd.Series(np.log(cl[:,0]),index=d.index).diff().rolling(20).std().to_numpy()*np.sqrt(252)
    ma=pd.DataFrame(cl,index=d.index).rolling(200).mean().to_numpy()
    value=np.zeros(3); cash=1.; target=None; records=[]
    for i in range(1,len(d)):
        if d.index[i].year<2017 or i<200:
            continue
        # Existing holdings marked from previous close to today's open.
        value*=op[i]/cl[i-1]
        nav=cash+value.sum()
        new=None
        first=target is None
        new_month=d.index[i].month!=d.index[i-1].month
        if mode=="hold" and first:
            new=np.array([1.,0.,0.])
        elif mode=="core":
            want=min(1.,.15/vol[i-1])
            if first or abs(want-target[0])>.10:
                new=np.array([want,0.,0.])
        elif mode in ("equal","trend") and (first or new_month):
            new=np.ones(3)/3
            if mode=="trend":
                new*=cl[i-1]>ma[i-1]
        turnover=0.
        if new is not None:
            turnover=np.abs(new-value/nav).sum()
            nav*=1-cost*turnover
            value=nav*new;cash=nav*(1-new.sum());target=new
        value*=cl[i]/op[i]
        records.append((d.index[i],cash+value.sum(),turnover,(value.sum()/(cash+value.sum()))))
    return pd.DataFrame(records,columns=["date","nav","turnover","invested"]).set_index("date")


def stats(x,previous=1.):
    ret=x.nav.pct_change()
    ret.iloc[0]=x.nav.iloc[0]/previous-1
    wealth=x.nav.to_numpy()/previous
    peak=np.maximum.accumulate(np.r_[1.,wealth])[1:]
    return {"n":len(x),"cagr":float(wealth[-1]**(252/len(x))-1),
            "sharpe":float(ret.mean()/ret.std()*np.sqrt(252)),
            "max_dd":float((wealth/peak-1).min()),
            "avg_invested":float(x.invested.mean()),"annual_turnover":float(x.turnover.sum()*252/len(x))}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--grouped",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    d,h=load(a.grouped)
    out={"source_sha256":h,"sessions":len(d),"from":str(d.index[0].date()),"to":str(d.index[-1].date()),"results":{}}
    for name in ["hold","core","equal","trend"]:
        out["results"][name]={}
        for cost in [.0005,.002]:
            x=simulate(d,name,cost)
            a1=x[x.index.year<=2021]; a2=x[x.index.year>=2022]
            out["results"][name][str(cost)]={"full":stats(x),"2017-21":stats(a1),
                                            "2022-26":stats(a2,a1.nav.iloc[-1]),
                                            "annual":{str(y):stats(xx, x.loc[x.index<xx.index[0],"nav"].iloc[-1] if xx.index[0]>x.index[0] else 1.) for y,xx in x.groupby(x.index.year)}}
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
