"""Build the U1 panel: Nasdaq-100 PIT members, Massive daily OHLCV with the lib.py fixes ported to OHLCV."""
import sys, os, glob, math, datetime as dt
import numpy as np, pandas as pd, yaml
ADJ, YDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PX = ['o', 'h', 'l', 'c']

def load(path):
    df = pd.read_csv(path)
    df = df[df['t'].notna()]
    d = pd.to_datetime(df['t'].astype('int64'), unit='ms').dt.normalize()
    out = pd.DataFrame({k: df[k].astype(float).values for k in PX + ['v']}, index=pd.DatetimeIndex(d.values))
    return out[~out.index.duplicated(keep='last')].sort_index()

D = {os.path.basename(f)[:-4]: load(f) for f in sorted(glob.glob(os.path.join(ADJ, '*.csv')))}
print('series loaded:', len(D))

RENAMES = [('SUNW','JAVA','2007-08-27'),('WFMI','WFM','2011-05-06'),('ERTS','EA','2011-12-20'),('HANS','MNST','2012-01-09'),
           ('KFT','MDLZ','2012-10-02'),('PCLN','BKNG','2018-02-27'),('QVCA','QRTEA','2018-04-09'),('CTRP','TCOM','2019-11-05'),
           ('SYMC','NLOK','2019-11-05'),('FB','META','2022-06-09'),('LINTA','QVCA','2014-10-07'),
           ('NWSA','FOXA','2013-07-01'),('FISV','FI','2023-06-07')]
SPIN_RENAMES = {('KFT','MDLZ'),('NWSA','FOXA'),('QVCA','QRTEA'),('SUNW','JAVA'),('HANS','MNST')}
SPLIT_RATIOS = [0.04,0.1,0.125,0.2,0.25,1/3,0.5,1,2,3,4,5,8,10]
JUNCTIONS = [('GOOG','2014-04-03'),('LMCA','2014-07-24'),('LMCA','2016-04-18'),('FOXA','2019-03-19'),('FOX','2019-03-19'),
             ('EXPE','2011-12-21'),('VOD','2014-02-24'),('DISCA','2014-08-07'),('DISCA','2008-10-16'),('IACI','2008-09-19')]
FACTORS = [('WDC','2025-02-24',1/1.32335),('ADP','2007-04-02',0.8993),('ADP','2014-10-01',0.8736),('EXC','2022-02-02',0.7081),
           ('MAR','2011-11-22',0.9504),('HON','2016-10-03',0.9944),('HON','2018-10-29',0.9704),('BIIB','2017-02-02',264.23/(264.23+0.5*44.98))]
junction_days = []   # (key, date) where the day's return is synthetic (zero) or a rename junction

def scaled(df, k, vol_too):
    out = df.copy(); out[PX] = out[PX] * k
    if vol_too: out['v'] = out['v'] / k
    return out

for p, s, d in RENAMES:
    P, S = D.get(p), D.get(s)
    if P is None or S is None: print('rename skipped (missing series):', p, s); continue
    d = pd.Timestamp(d); pb, sa = P[P.index < d], S[S.index >= d]
    if pb.empty or sa.empty: print('rename skipped (no overlap):', p, s); continue
    k = sa['c'].iloc[0] / pb['c'].iloc[-1]; snapped = False
    if (p, s) not in SPIN_RENAMES:
        c = min(SPLIT_RATIOS, key=lambda c: abs(math.log(k / c)))
        if abs(math.log(k / c)) < 0.15: k = c; snapped = True
    D[s] = pd.concat([scaled(pb, k, snapped), sa]).sort_index()
    D[p] = pd.concat([pb, scaled(sa, 1 / k, snapped)]).sort_index()
    if not snapped: junction_days += [(s, sa.index[0]), (p, sa.index[0])]
    print('rename %-5s -> %-5s at %s  k=%.4f %s' % (p, s, d.date(), k, 'split-snapped' if snapped else 'zero-return junction'))
for t, d in JUNCTIONS:
    if t not in D: print('junction skipped (missing):', t); continue
    s = D[t]; d = pd.Timestamp(d); pre, post = s.index < d, s.index >= d
    if not pre.any() or not post.any(): print('junction skipped (no data):', t, d.date()); continue
    k = s.loc[post, 'c'].iloc[0] / s.loc[pre, 'c'].iloc[-1]
    s.loc[pre, PX] = s.loc[pre, PX] * k; junction_days.append((t, s.index[post][0]))
    print('junction %-5s %s k=%.4f' % (t, d.date(), k))
for t, d, fac in FACTORS:
    if t not in D: print('factor skipped (missing):', t); continue
    s = D[t]; pre = s.index < pd.Timestamp(d); s.loc[pre, PX] = s.loc[pre, PX] * fac
    print('factor %-5s %s f=%.4f' % (t, d, fac))

cal = D['QQQQ'].index.union(D['QQQ'].index) if 'QQQQ' in D else D['QQQ'].index
cal = cal[(cal >= '2006-01-01') & (cal <= '2026-11-12')]
print('calendar:', cal[0].date(), '..', cal[-1].date(), len(cal), 'sessions')

# point-in-time membership from the YAML files (read as data)
mem_by_date = {}
for y in range(2007, 2027):
    doc = yaml.load(open(os.path.join(YDIR, 'n100-ticker-changes-%d.yaml' % y)), Loader=yaml.BaseLoader)  # BaseLoader: every scalar stays a string (ticker ON is not a boolean)
    cur = set(doc['tickers_on_Jan_1']); ch = doc.get('changes') or {}
    assert all(isinstance(x, str) for x in cur)
    ch = sorted((pd.Timestamp(str(k)), v) for k, v in ch.items())
    i = 0
    for d in cal[(cal.year == y)]:
        while i < len(ch) and ch[i][0] <= d:
            v = ch[i][1] if isinstance(ch[i][1], dict) else {}
            cur = (cur - set(v.get('difference') or [])) | set(v.get('union') or []); i += 1
        mem_by_date[d] = frozenset(cur)
all_members = sorted(set().union(*mem_by_date.values()))
def key_of(t, d):
    if t == 'MNST' and d < pd.Timestamp('2012-01-09'): return None
    return t if t in D else None
keys = sorted({t for t in all_members if t in D})
no_daily = sorted(set(all_members) - set(D))
print('member tickers ever:', len(all_members), ' with a daily series:', len(keys), ' without:', len(no_daily), no_daily)
kidx = {k: i for i, k in enumerate(keys)}
T, N = len(cal), len(keys)
mats = {f: np.full((T, N), np.nan) for f in PX + ['v']}
for k in keys:
    s = D[k].reindex(cal)
    for f in PX + ['v']: mats[f][:, kidx[k]] = s[f].values
member = np.zeros((T, N), bool); tot = np.zeros(T, int); miss_rows = []
for ti, d in enumerate(cal):
    if d not in mem_by_date: continue
    ms = mem_by_date[d]; tot[ti] = len(ms)
    for t in ms:
        k = key_of(t, d)
        if k is None: miss_rows.append((d.year, t)); continue
        member[ti, kidx[k]] = True
junc = np.zeros((T, N), bool); cpos = {d: i for i, d in enumerate(cal)}
for k, d in junction_days:
    if k in kidx and d in cpos: junc[cpos[d], kidx[k]] = True
priced = member & np.isfinite(mats['c'])
yrs = np.array([d.year for d in cal])
print('\nyear  sessions  avg members  avg priced  coverage')
for y in range(2007, 2027):
    m = yrs == y
    print('%d  %5d  %9.1f  %9.1f  %7.2f%%' % (y, m.sum(), tot[m].mean(), priced[m].sum(1).mean(), 100 * priced[m].sum() / max(1, tot[m].sum())))
import json
json.dump({str(y): round(100 * priced[yrs == y].sum() / max(1, tot[yrs == y].sum()), 1) for y in range(2007, 2027)}, open(os.path.join(os.path.dirname(OUT), 'u1_coverage.json'), 'w'))
mm = pd.DataFrame(miss_rows, columns=['year', 'ticker'])
print('\nmember-days without a daily series, by ticker:', mm.groupby('ticker').size().sort_values(ascending=False).to_dict())
np.savez_compressed(OUT, dates=np.array([int(d.strftime('%Y%m%d')) for d in cal]), keys=np.array(keys), member=member, junction=junc,
                    **{f: mats[f] for f in PX + ['v']})
# data-quality listing: extreme one-day moves while a member
c = mats['c']; r = c[1:] / c[:-1] - 1
ii = np.argwhere((np.abs(r) > 0.30) & member[1:])
print('\n|1-day return| > 30%% while a member: %d rows' % len(ii))
for ti, ni in ii: print('  %s %-6s %+.1f%%%s' % (cal[ti + 1].date(), keys[ni], 100 * r[ti, ni], '  [junction]' if junc[ti + 1, ni] else ''))
# OHLC consistency
bad = (mats['h'] < mats['l']) | (mats['c'] > mats['h'] * 1.0001) | (mats['c'] < mats['l'] * 0.9999) | (mats['o'] > mats['h'] * 1.0001) | (mats['o'] < mats['l'] * 0.9999)
print('OHLC inconsistencies while a member:', int((bad & member).sum()), ' zero/neg close:', int(((c <= 0) & member).sum()), ' zero volume while member:', int(((mats['v'] <= 0) & member).sum()))
