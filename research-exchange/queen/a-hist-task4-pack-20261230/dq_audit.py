#!/usr/bin/env python3
"""A-hist pre-Task-4 data-quality audit (Queen, 2026-12-30). Counts only: no returns, no rankings, no price levels written."""
import pandas as pd, numpy as np, hashlib, os, json
D='/workspace/a-hist-vetting-20261230/raw/data/'
OUT='/workspace/a-hist-task4-20261230/dq/'
os.makedirs(OUT, exist_ok=True)
EXP={'prices.parquet':'b99e82ba903eae4014ba31ba11018fc4062306e07d6a86ba209c9911ed8d789c',
     'members.parquet':'d9b348568659a29f76b2ea3fb494f3d7a30126fdfd76a971f1e5367f68e60ef3',
     'membership_intervals.parquet':'a68fc79922980db6545d2d23e2e2ad8ac90c0a03072efeeb3dcbe1f73349998b'}
for f,h in EXP.items():
    got=hashlib.sha256(open(D+f,'rb').read()).hexdigest()
    assert got==h, (f, got)
    print('hash ok', f)

p=pd.read_parquet(D+'prices.parquet', columns=['date','ticker','close','volume','source']).sort_values(['ticker','date']).reset_index(drop=True)
iv=pd.read_parquet(D+'membership_intervals.parquet')
spy=pd.read_parquet(D+'prices.parquet', columns=['date','ticker'])
cal=np.array(sorted(spy.loc[spy.ticker=='SPY','date'].unique()))
cal=pd.DatetimeIndex(cal)

# flat-close streak ending at each row, along the ticker's own sessions in prices.parquet
same=(p.close==p.groupby('ticker').close.shift(1))
grp=(~same).cumsum()
p['flat_streak_ending']=p.groupby(grp).cumcount()+1   # 1 = differs from previous session
# streak covering the row (run length of the identical-close run the row belongs to)
p['flat_run_covering']=p.groupby(grp).flat_streak_ending.transform('max')

def members_on(day):
    m=iv[(iv.start<=day)&(iv.end.isna()|(iv.end>day))]
    return m.ticker.tolist()

# ---------- month-end member-months 1995-12..2005-01 ----------
lo,hi=pd.Timestamp('1995-12-01'),pd.Timestamp('2005-01-31')
cw=cal[(cal>=lo)&(cal<=hi)]
s=pd.Series(cw)
month_ends=pd.DatetimeIndex(s.groupby(s.dt.to_period('M')).max().values)
rows=[]
for me in month_ends:
    for t in members_on(me):
        rows.append((me,t))
mm=pd.DataFrame(rows,columns=['date','ticker'])
print('month-end member-months', len(mm), 'month-ends', len(month_ends))
px=p.set_index(['ticker','date'])
j=mm.join(px, on=['ticker','date'])
print('month-end rows without a price row', j.close.isna().sum())

def flags(df):
    df=df.copy()
    df['volume_is_null']=df.volume.isna()
    df['volume_is_zero']=df.volume.eq(0)
    df['is_carried_patch']=df.source.eq('carried-patch')
    for k in (3,5,10):
        df[f'flat_ending_ge{k}']=df.flat_streak_ending>=k
        df[f'flat_covering_ge{k}']=df.flat_run_covering>=k
    return df
j=flags(j)
j['month']=j.date.dt.strftime('%Y-%m')
j['year']=j.date.dt.year

# ---------- daily member-days ----------
drows=[]
for d in cw:
    for t in members_on(d):
        drows.append((d,t))
dd=pd.DataFrame(drows,columns=['date','ticker'])
dj=dd.join(px, on=['ticker','date'])
print('daily member-days', len(dd), 'without price row', dj.close.isna().sum())
dj=flags(dj)
dj['year']=dj.date.dt.year

FL=['flat_ending_ge3','flat_ending_ge5','flat_ending_ge10','flat_covering_ge3','flat_covering_ge5','flat_covering_ge10','volume_is_zero','volume_is_null','is_carried_patch']
summ=[]
for scope,df in (('month_end_member_months',j),('daily_member_days',dj)):
    summ.append(dict(scope=scope,breakdown='all',key='all',rows=len(df),**{f:int(df[f].sum()) for f in FL}))
    for y,g in df.groupby('year'):
        summ.append(dict(scope=scope,breakdown='year',key=str(y),rows=len(g),**{f:int(g[f].sum()) for f in FL}))
    for src,g in df.groupby(df.source.fillna('<no price row>')):
        summ.append(dict(scope=scope,breakdown='source',key=src,rows=len(g),**{f:int(g[f].sum()) for f in FL}))

# overlaps (month-end and daily)
for scope,df in (('month_end_member_months',j),('daily_member_days',dj)):
    f5=df.flat_ending_ge5; fz=df.volume_is_zero; fn=df.volume_is_null; cp=df.is_carried_patch
    ov={
     'flat_ending_ge5 & zero_volume':f5&fz,'flat_ending_ge5 & null_volume':f5&fn,'flat_ending_ge5 & carried_patch':f5&cp,
     'zero_volume & carried_patch':fz&cp,'null_volume & carried_patch':fn&cp,'zero_volume & null_volume':fz&fn,
     'flat_covering_ge5 & carried_patch':df.flat_covering_ge5&cp,
     'any_of_flat_ending_ge5_zero_carried':f5|fz|cp,
    }
    for k,v in ov.items():
        summ.append(dict(scope=scope,breakdown='overlap',key=k,rows=len(df),**{'count':int(v.sum())}))
S=pd.DataFrame(summ)
S.to_csv(OUT+'data_quality_summary.csv',index=False)

flagged=j[j.flat_ending_ge3|j.flat_covering_ge3|j.volume_is_zero|j.volume_is_null|j.is_carried_patch].copy()
out=flagged[['month','ticker','source','volume_is_null','volume_is_zero','is_carried_patch']].copy()
out['flat_close_streak_len']=flagged.flat_streak_ending.astype(int)
out['flat_close_run_covering_len']=flagged.flat_run_covering.astype(int)
out=out.sort_values(['month','ticker'])
out.to_csv(OUT+'data_quality_flagged_month_ends.csv',index=False)
print('flagged month-end rows written', len(out))

# ---------- execution dates: first session after each signal month-end, signals 1996-12..2004-12 ----------
sess_idx={d:i for i,d in enumerate(cal)}
sig=[me for me in month_ends if pd.Timestamp('1996-12-01')<=me<=pd.Timestamp('2004-12-31')]
erows=[]
for S_ in sig:
    dx=cal[sess_idx[S_]+1]
    for t in members_on(S_):
        spells=iv[iv.ticker==t]
        seasoned=((spells.start<=S_-pd.Timedelta(days=365))&(spells.end.isna()|(spells.end>S_))).any()
        erows.append((S_,dx,t,seasoned))
ex=pd.DataFrame(erows,columns=['signal','date','ticker','eligible'])
ex=ex.join(px, on=['ticker','date'])
ex=flags(ex)
ex['year']=ex.date.dt.year
ex['exec_month']=ex.date.dt.strftime('%Y-%m')
for scope,df in (('execution_first_session_all_members',ex),('execution_first_session_eligible',ex[ex.eligible])):
    summ.append(dict(scope=scope,breakdown='all',key='all',rows=len(df),missing_close=int(df.close.isna().sum()),**{f:int(df[f].sum()) for f in FL}))
    for y,g in df.groupby('year'):
        summ.append(dict(scope=scope,breakdown='year',key=str(y),rows=len(g),missing_close=int(g.close.isna().sum()),**{f:int(g[f].sum()) for f in FL}))
    for src,g in df.groupby(df.source.fillna('<no price row>')):
        summ.append(dict(scope=scope,breakdown='source',key=src,rows=len(g),missing_close=int(g.close.isna().sum()),**{f:int(g[f].sum()) for f in FL}))
S=pd.DataFrame(summ)
S.to_csv(OUT+'data_quality_summary.csv',index=False)
miss=ex[ex.close.isna()]
print('execution rows', len(ex), 'signals', len(sig), 'missing close', len(miss), 'missing & eligible', int((miss.eligible).sum()))
print('missing detail:', miss[['signal','date','ticker','eligible']].astype(str).values.tolist())
# eligible missing but ticker still member on execution date?
for _,r in miss.iterrows():
    still = r.ticker in members_on(r.date)
    last = p[(p.ticker==r.ticker)].date.max()
    print('  ', r.ticker, 'signal', r.signal.date(), 'exec', r.date.date(), 'eligible', r.eligible, 'member_on_exec', still, 'series_last', last.date())
cp=ex[ex.is_carried_patch]
print('carried-patch on execution rows', len(cp), 'eligible', int(cp.eligible.sum()))
print(cp[['signal','date','ticker','eligible']].astype(str).values.tolist())
ex[ex.flat_ending_ge3|ex.flat_covering_ge3|ex.volume_is_zero|ex.volume_is_null|ex.is_carried_patch|ex.close.isna()][
  ['exec_month','ticker','eligible','source','volume_is_null','volume_is_zero','is_carried_patch','flat_streak_ending','flat_run_covering']
].rename(columns={'flat_streak_ending':'flat_close_streak_len','flat_run_covering':'flat_close_run_covering_len'}).sort_values(['exec_month','ticker']).to_csv(OUT+'data_quality_flagged_execution_days.csv',index=False)

pd.set_option('display.width',250)
print(S[S.breakdown.isin(['all'])].to_string())
print(S[(S.breakdown=='source')].to_string())
print(S[(S.breakdown=='overlap')].to_string())
print(S[(S.breakdown=='year')].to_string())
