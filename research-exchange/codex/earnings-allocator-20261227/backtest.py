"""Reproducible exploratory earnings-event prediction study. See SPEC.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRICE = ["pre20", "pre5", "vol20", "reaction", "relvol", "logdv"]
EARN = ["eps_surprise", "rev_surprise", "eps_beat", "rev_beat"]
COST = .002
SEED = 271226


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build(root):
    p = root / "data/cache/ohlcv/ohlcv_poly_9b9831fccd02_2023-07-09_2026-09-19.parquet"
    bars = pd.read_parquet(p)
    bars["date"] = pd.to_datetime(bars.date)
    spy = bars[bars._ticker == "SPY"].sort_values("date").set_index("date")
    if not spy.index.is_unique:
        raise ValueError("Duplicate SPY calendar dates")
    cal = spy.index
    spyo, spyc = spy.open.to_numpy(), spy.close.to_numpy()
    rows, counts = [], dict(reports=0, invalid_fundamentals=0, warmup_or_truncated=0,
                            liquidity_or_feature_missing=0, missing_entry_exit=0, accepted=0)
    earn_hash = hashlib.sha256()
    for sym, sub in bars.groupby("_ticker", sort=True):
        path = root / "data/cache/earnings" / (sym + ".json")
        if not path.exists():
            continue
        raw = path.read_bytes()
        earn_hash.update(sym.encode() + b"\0" + raw)
        events = json.loads(raw)
        if not isinstance(events, list):
            continue
        if sub.date.duplicated().any():
            raise ValueError(f"Duplicate bars: {sym}")
        b = sub.set_index("date").reindex(cal)
        c, o, v = (b[k].to_numpy(dtype=float) for k in ["close", "open", "volume"])
        cc = pd.Series(c)
        dv = pd.Series(c*v).rolling(20).mean().to_numpy()
        v20 = pd.Series(v).rolling(20).mean().to_numpy()
        sigma = cc.pct_change(fill_method=None).rolling(20).std().to_numpy()
        seen = set()
        for e in events:
            date = pd.Timestamp(e.get("date"))
            if pd.isna(date) or date < cal[0] or date > cal[-1] or date in seen:
                continue
            seen.add(date)
            counts["reports"] += 1
            try:
                ea, ee, ra, re = map(float, [e.get(k) for k in
                    ["epsActual", "epsEstimated", "revenueActual", "revenueEstimated"]])
                if not all(np.isfinite([ea, ee, ra, re])) or re <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                counts["invalid_fundamentals"] += 1
                continue
            prev = cal.searchsorted(date, side="left") - 1
            sig = cal.searchsorted(date, side="right")
            entry, exit_ = sig + 1, sig + 10
            if prev < 21 or exit_ >= len(cal):
                counts["warmup_or_truncated"] += 1
                continue
            feature_bars = [c[prev], c[prev-20], c[prev-5], c[sig], v[sig], v20[prev], sigma[prev], dv[prev]]
            if not np.all(np.isfinite(feature_bars)) or min(feature_bars[:4]) <= 0 or v20[prev] <= 0 or c[prev] < 5 or dv[prev] < 2e6:
                counts["liquidity_or_feature_missing"] += 1
                continue
            if not np.isfinite(o[entry]) or not np.isfinite(c[exit_]) or min(o[entry],c[exit_]) <= 0:
                counts["missing_entry_exit"] += 1
                continue
            r = c[exit_]/o[entry]-1
            # Split or corrupt bars can create false extreme returns; no ex-post deletion.
            s = spyc[exit_]/spyo[entry]-1
            eps = (ea-ee)/max(abs(ee), .05)
            rev = (ra-re)/re
            rows.append(dict(symbol=sym, report=date, signal=cal[sig], entry=cal[entry], exit=cal[exit_],
                year=cal[sig].year, ret=r, spy=s, hit=int(r >= .10),
                pre20=np.clip(c[prev]/c[prev-20]-1,-1,2), pre5=np.clip(c[prev]/c[prev-5]-1,-1,2),
                vol20=sigma[prev], reaction=np.clip(c[sig]/c[prev]-1,-1,2),
                relvol=np.log1p(v[sig]/v20[prev]), logdv=np.log(dv[prev]),
                eps_surprise=np.clip(eps,-3,3), rev_surprise=np.clip(rev,-1,3),
                eps_beat=int(ea>ee), rev_beat=int(ra>re),
                double_beat=int(eps>=.10 and rev>=.02)))
            counts["accepted"] += 1
    return pd.DataFrame(rows).sort_values(["signal","symbol"]), counts, {
        "polygon_parquet_sha256":digest(p), "earnings_input_stream_sha256":earn_hash.hexdigest(),
        "price_rows":len(bars), "price_tickers":bars._ticker.nunique(),
        "first_session":str(cal[0].date()), "last_session":str(cal[-1].date())}


def summary(x):
    if x.empty:
        return {"n":0}
    excess=x.ret-x.spy
    # Resample months to respect overlapping holding periods and correlated events.
    month=x.assign(excess=excess).groupby(x.signal.dt.to_period("M")).excess.agg(["sum","count"])
    rng=np.random.default_rng(SEED)
    idx=rng.integers(0,len(month),size=(2000,len(month)))
    draws=month["sum"].to_numpy()[idx].sum(1)/month["count"].to_numpy()[idx].sum(1)
    # Gross contributions of positive excess, shows concentration, not a counterfactual portfolio.
    contrib=x.assign(excess=excess).groupby("symbol").excess.sum().sort_values(ascending=False)
    biggest=contrib.head(1)
    removed=x[~x.symbol.isin(biggest.index)]
    return {"n":len(x),"hit_rate":x.hit.mean(),"win_rate_net":(x.ret>COST).mean(),
        "mean_net":x.ret.mean()-COST,"mean_net_50bp":x.ret.mean()-.005,
        "mean_spy":x.spy.mean(),"mean_excess_same_cost":excess.mean(),
        "excess_ci_month_block":np.quantile(draws,[.025,.975]).tolist(),
        "median_net":x.ret.median()-COST,
        "top_contributor":str(biggest.index[0]),"excess_without_top":(removed.ret-removed.spy).mean(),
        "months":len(month), "unique_symbols":x.symbol.nunique()}


def evaluate(df):
    tests=[]
    result={}
    for year in [2025,2026]:
        test=df[df.year==year].copy()
        train=df[(df.year<year)&(df.exit<test.signal.min())].copy()
        if test.empty or train.empty:
            raise ValueError("Empty time split")
        test["base_prob"]=train.hit.mean()
        for name,features in [("price",PRICE),("earnings",EARN),("combined",PRICE+EARN)]:
            model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                                LogisticRegression(C=.1,max_iter=1000))
            model.fit(train[features],train.hit)
            yhat=model.predict_proba(train[features])[:,1]
            th=float(np.quantile(yhat,.9))
            test[name+"_prob"]=model.predict_proba(test[features])[:,1]
            test[name+"_pick"]=test[name+"_prob"]>=th
        test["double_pick"]=test.double_beat.astype(bool)
        tests.append(test)
        result[str(year)]={"train_n":len(train),"train_last_exit":str(train.exit.max().date()),
                           "test_first_signal":str(test.signal.min().date())}
    pooled=pd.concat(tests)
    for key,x in [(str(y),pooled[pooled.year==y]) for y in [2025,2026]]+[("pooled",pooled)]:
        out=result.setdefault(key,{})
        out["all"]=summary(x)
        out["base_brier"]=brier_score_loss(x.hit,x.base_prob)
        for name in ["price","earnings","combined","double"]:
            pick=x[x[name+"_pick"]]
            sub=summary(pick)
            sub["selection_fraction"]=len(pick)/len(x)
            if name!="double":
                sub["auc"]=roc_auc_score(x.hit,x[name+"_prob"])
                sub["brier"]=brier_score_loss(x.hit,x[name+"_prob"])
                sub["mean_predicted_probability_selected"]=pick[name+"_prob"].mean()
            out[name]=sub
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mas-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    df,counts,prov=build(a.mas_root)
    out={"counts":counts,"provenance":prov,"results":evaluate(df)}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
