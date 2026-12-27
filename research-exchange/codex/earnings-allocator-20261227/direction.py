"""Explore expected relative returns rather than a 10% classification target."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from backtest import build, summary, PRICE, EARN


def evaluate(df):
    tests=[]
    results={}
    for year in [2025,2026]:
        test=df[df.year==year].copy()
        train=df[(df.year<year)&(df.exit<test.signal.min())].copy()
        for name,features in [("price",PRICE),("combined",PRICE+EARN)]:
            model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100))
            model.fit(train[features],np.clip(train.ret-train.spy,-.30,.30))
            th=np.quantile(model.predict(train[features]),.9)
            test[name+"_pred"]=model.predict(test[features])
            test[name+"_pick"]=test[name+"_pred"]>=th
        tests.append(test)
        results[str(year)]={"train_n":len(train)}
    pooled=pd.concat(tests)
    for key,x in [(str(y),pooled[pooled.year==y]) for y in [2025,2026]]+[("pooled",pooled)]:
        out=results.setdefault(key,{})
        out["all"]=summary(x)
        for name in ["price","combined"]:
            pick=x[x[name+"_pick"]]
            s=summary(pick)
            s["selection_fraction"]=len(pick)/len(x)
            s["spearman_excess"]=float(x[name+"_pred"].corr(x.ret-x.spy,method="spearman"))
            s["predicted_excess_selected"]=float(pick[name+"_pred"].mean())
            out[name]=s
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mas-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    df,counts,prov=build(a.mas_root)
    out={"counts":counts,"provenance":prov,"results":evaluate(df)}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))
