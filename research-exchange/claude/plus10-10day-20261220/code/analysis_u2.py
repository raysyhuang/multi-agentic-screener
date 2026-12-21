"""U2 replication (base rates only): S&P 500 PIT members, daily closes, mechanical cleaning per SPEC section 1 + A2."""
import sys, json, math
import numpy as np, pandas as pd
from scipy.stats import norm
D, OUT = sys.argv[1], sys.argv[2]
H, SEED, NBOOT, BLOCK = 10, 20261220, 2000, 20
ERAS = {'2005': dict(px='queen/spmo-topk-20261113/data/derived_daily_closes_2005_px.csv.gz', pack='queen/w10h2-w12h4-oos-2005-2015-20261112/pack', first=20050103, last=20141231),
        '2015': dict(px='queen/spmo-topk-20261113/data/derived_daily_closes_2015_px.csv.gz', pack='shared/inputs-pack-full-20261109', first=20150102, last=20261028)}
EDGES = [.20, .30, .40, .50, .60, .80]; LABELS = ['<20%', '20-30%', '30-40%', '40-50%', '50-60%', '60-80%', '80%+']
def lag(x, k):
    out = np.full_like(x, np.nan, dtype=float); out[k:] = x[:-k]; return out
def fwd(x, k):
    out = np.full_like(x, np.nan, dtype=float); out[:-k] = x[k:]; return out
parts = []; log = {}
for era, cfg in ERAS.items():
    df = pd.read_csv(f"{D}/{cfg['px']}", usecols=['engine_ticker', 'date', 'close'], dtype={'engine_ticker': str})
    df['d'] = df['date'].str.replace('-', '').astype(int)
    per = df.groupby('d').size(); cal = np.sort(per[per >= 100].index.values)           # sessions = dates with >= 100 names
    df = df[df['d'].isin(cal)]
    P = df.pivot(index='d', columns='engine_ticker', values='close').reindex(cal)
    tick = P.columns.values; c = P.values.astype(float); T, N = c.shape
    fin = np.isfinite(c)
    # (b) row after a gap of more than one session
    prev = lag(c, 1); gap_row = fin & ~np.isfinite(prev)
    first_row = np.zeros((T, N), bool); first_idx = np.argmax(fin, 0); first_row[first_idx, np.arange(N)] = fin[first_idx, np.arange(N)]
    flag_b = gap_row & ~first_row
    r = c / prev - 1; lr = np.log(c / prev)
    flag_c = np.isfinite(r) & (np.abs(r) >= 0.50)
    a, b = lr, fwd(lr, 1)
    jr = np.isfinite(a) & np.isfinite(b) & (np.abs(a) >= 0.18) & (np.sign(a) != np.sign(b)) & (np.abs(a + b) <= 0.25 * np.abs(a))
    flag_d = jr | np.vstack([np.zeros((1, N), bool), jr[:-1]])
    ca = pd.read_csv(f"{D}/{cfg['pack']}/corporate_actions_applied.csv", dtype=str)
    flag_e = np.zeros((T, N), bool); cpos = {d: i for i, d in enumerate(cal)}; tpos = {t: i for i, t in enumerate(tick)}; ca_hit = 0
    for t, d in zip(ca['engine_ticker'], ca['ex_date']):
        if not isinstance(d, str) or t not in tpos: continue
        di = int(d.replace('-', ''))
        j = np.searchsorted(cal, di)          # first session on/after the ex-date
        if j < T: flag_e[j, tpos[t]] = True; ca_hit += 1
    drop = jr.sum(0) >= 3                    # (f)
    flag = flag_b | flag_c | flag_d | flag_e
    lr_clean = np.where(flag, 0.0, lr)
    sig = pd.DataFrame(lr_clean).rolling(60, min_periods=55).std().values
    ann = sig * math.sqrt(252)
    last10 = np.full((T, N), np.nan); last7 = np.full((T, N), np.nan); flag_fwd = np.zeros((T, N), bool)
    for k in range(1, H + 1):
        ck = fwd(c, k); last10 = np.where(np.isfinite(ck), ck, last10)
        if k <= 7: last7 = np.where(np.isfinite(ck), ck, last7)
        flag_fwd[:-k] |= flag[k:]
    R10 = last10 / c - 1; R7 = last7 / c - 1
    mem = np.zeros((T, N), bool)
    mi = pd.read_csv(f"{D}/{cfg['pack']}/membership_intervals.csv", dtype=str)
    for t, s, e in zip(mi['engine_ticker'], mi['start_date'], mi['end_date_exclusive']):
        if t not in tpos: continue
        s_i = int(s.replace('-', '')); e_i = int(e.replace('-', '')) if isinstance(e, str) and e else 99999999
        mem[(cal >= s_i) & (cal < e_i), tpos[t]] = True
    in_range = ((cal >= cfg['first']) & (cal <= cfg['last']))[:, None]
    priced_mem = mem & fin & in_range
    elig = priced_mem & np.isfinite(sig) & np.isfinite(R10) & ~flag & ~flag_fwd & ~drop[None, :]
    members_listed = mem & in_range
    log[era] = dict(sessions=int(in_range.sum()), tickers=int(N), member_days=int(members_listed.sum()), priced_member_days=int(priced_mem.sum()),
                    eligible=int(elig.sum()), flag_b=int((flag_b & priced_mem).sum()), flag_c=int((flag_c & priced_mem).sum()), flag_d=int((flag_d & priced_mem).sum()),
                    flag_e=int((flag_e & priced_mem).sum()), ca_rows_mapped=int(ca_hit), dropped_tickers=[str(x) for x in tick[drop]],
                    excluded_by_flags=int((priced_mem & np.isfinite(sig) & np.isfinite(R10)).sum() - elig.sum()),
                    avg_members_per_date=float(members_listed.sum() / in_range.sum()), avg_eligible_per_date=float(elig.sum() / in_range.sum()))
    ti = np.broadcast_to(np.arange(T)[:, None], (T, N))[elig]
    parts.append(pd.DataFrame(dict(era=era, d=cal[ti], ann=ann[elig], sig=sig[elig], r10=R10[elig], r7=R7[elig])))
    print(era, json.dumps(log[era]))
X = pd.concat(parts, ignore_index=True)
X['up'] = X.r10 >= 0.10; X['dn'] = X.r10 <= -0.10; X['up7'] = X.r7 >= 0.10; X['dn7'] = X.r7 <= -0.10
X['mod'] = norm.sf(0.10 / (X.sig * math.sqrt(10))); X['mod7'] = norm.sf(0.10 / (X.sig * math.sqrt(7)))
X['b'] = np.digitize(X.ann, EDGES)
ud = np.sort(X.d.unique()); dpos = pd.Series(np.arange(len(ud)), index=ud); X['blk'] = (dpos.loc[X.d].values // BLOCK)
NB = int(X.blk.max()) + 1; rng = np.random.default_rng(SEED); draws = rng.integers(0, NB, size=(NBOOT, NB))
def ci(x, blk):
    num = np.bincount(blk, weights=x, minlength=NB); den = np.bincount(blk, minlength=NB).astype(float)
    s = num[draws].sum(1) / den[draws].sum(1); return float(np.nanpercentile(s, 2.5)), float(np.nanpercentile(s, 97.5))
def table(df):
    rows = []
    for b in list(range(7)) + ['all']:
        m = df if b == 'all' else df[df.b == b]
        if len(m) == 0: continue
        lo, hi = ci(m.up.values.astype(float), m.blk.values); alo, ahi = ci(m.up.values.astype(float) - m.dn.values.astype(float), m.blk.values)
        rows.append(dict(bucket=LABELS[b] if b != 'all' else 'All', n=int(len(m)), share=len(m) / len(df), mean_ann_vol=float(m.ann.mean()), p_up10=float(m.up.mean()), p_up10_lo=lo, p_up10_hi=hi,
                         p_dn10=float(m.dn.mean()), model_up10=float(m['mod'].mean()), asym=float(m.up.mean() - m.dn.mean()), asym_lo=alo, asym_hi=ahi,
                         mean_r10=float(m.r10.mean()), median_r10=float(m.r10.median()), p_up7=float(m.up7.mean()), p_dn7=float(m.dn7.mean()), model_up7=float(m['mod7'].mean())))
    return rows
res = dict(meta=dict(universe='S&P 500 point-in-time members (closes only)', first=int(X.d.min()), last=int(X.d.max()), eligible=int(len(X)), n_dates=int(len(ud))), log=log,
           base=table(X), base_2005=table(X[X.era == '2005']), base_2015=table(X[X.era == '2015']))
g = X.groupby('d').agg(n=('up', 'size'), up=('up', 'sum'), dn=('dn', 'sum'))
res['per_date'] = dict(mean=float(g.up.mean()), median=float(g.up.median()), p90=float(g.up.quantile(.9)), max=int(g.up.max()), share_zero=float((g.up == 0).mean()), mean_names=float(g.n.mean()),
                       mean_dn=float(g.dn.mean()), median_dn=float(g.dn.median()))
g['y'] = g.index // 10000; X['y'] = X.d // 10000
res['by_year'] = [dict(year=int(y), p_up10=float(k.up.sum() / k.n.sum()), p_dn10=float(k.dn.sum() / k.n.sum()), med_vol=float(X.loc[X.y == y, 'ann'].median()), avg_up_per_date=float(k.up.mean())) for y, k in g.groupby('y')]
def auc(score, y):
    order = np.argsort(score, kind='mergesort'); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1 = y.sum(); n0 = len(y) - n1; return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
res['auc'] = dict(up10=auc(X.ann.values, X.up.values), dn10=auc(X.ann.values, X.dn.values))
json.dump(res, open(OUT, 'w'), indent=1)
print('\nBASE RATES (U2)   bucket n share vol | P(up10) [CI] P(dn10) model | asym [CI] | meanR10 | 7d: up dn model')
for name in ('base', 'base_2005', 'base_2015'):
    print('--', name)
    for b in res[name]:
        print('%-7s %8d %5.1f%% %4.0f%% | %5.1f%% [%4.1f,%4.1f] %5.1f%% %5.1f%% | %+5.1f [%+5.1f,%+5.1f] | %+5.2f%% | %4.1f %4.1f %4.1f' % (b['bucket'], b['n'], 100 * b['share'], 100 * b['mean_ann_vol'],
              100 * b['p_up10'], 100 * b['p_up10_lo'], 100 * b['p_up10_hi'], 100 * b['p_dn10'], 100 * b['model_up10'], 100 * b['asym'], 100 * b['asym_lo'], 100 * b['asym_hi'], 100 * b['mean_r10'],
              100 * b['p_up7'], 100 * b['p_dn7'], 100 * b['model_up7']))
print('per date:', res['per_date']); print('auc:', res['auc'])
print('by year:', [(r['year'], round(100 * r['p_up10'], 1), round(100 * r['p_dn10'], 1), round(r['avg_up_per_date'], 1)) for r in res['by_year']])
