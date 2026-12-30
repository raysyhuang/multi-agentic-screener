#!/usr/bin/env python3
"""Build the frozen A-hist pack (Queen, 2026-12-30).

Reads the SHA-256 pinned Johnbrick123/sp500-data release files and writes the pack.
Builds prices, membership, eligibility and schedules only. It computes no rule return,
no ranking and no portfolio value.

Price basis (see SPEC_AHIST.md section 4):
  rank/execution price = split-adjusted, price-only close, additionally adjusted for
  spin-offs / distributions-in-kind (spinoffs.csv of the source repo, git history) and
  for special cash distributions (recorded distribution > 10% of the prior close).
  Ordinary cash dividends are NOT included.
"""
import hashlib, os, sys, gzip, io
import numpy as np
import pandas as pd

RAW = '/workspace/a-hist-vetting-20261230/raw/data/'
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'ref')
PACK = os.path.join(HERE, 'pack')
EXPECTED = {
    'prices.parquet': 'b99e82ba903eae4014ba31ba11018fc4062306e07d6a86ba209c9911ed8d789c',
    'members.parquet': 'd9b348568659a29f76b2ea3fb494f3d7a30126fdfd76a971f1e5367f68e60ef3',
    'membership_intervals.parquet': 'a68fc79922980db6545d2d23e2e2ad8ac90c0a03072efeeb3dcbe1f73349998b',
}
SPECIAL_DIST_THRESHOLD = 0.10   # recorded distribution > 10% of prior close => special distribution, kept in the price return
SPIN_DIVERGENCE = 0.005         # |adj return / split-adjusted price return - 1| > 0.5% on a no-dividend day => distribution in kind / share conversion

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_csv(df, path):
    df.to_csv(path, index=False, lineterminator='\n', float_format='%.10g')

def write_csv_gz(df, path):
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator='\n', float_format='%.10g')
    with open(path, 'wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            gz.write(buf.getvalue().encode('utf-8'))

def main():
    os.makedirs(PACK, exist_ok=True)
    for f, h in EXPECTED.items():
        got = sha256(RAW + f)
        if got != h:
            sys.exit(f'INPUT HASH MISMATCH {f}: {got}')
    spin_path = os.path.join(REF, 'spinoffs.csv')
    p = pd.read_parquet(RAW + 'prices.parquet').sort_values(['ticker', 'date']).reset_index(drop=True)
    iv = pd.read_parquet(RAW + 'membership_intervals.parquet')
    spins = pd.read_csv(spin_path, parse_dates=['ex_date'])
    spin_keys = set(zip(spins.ticker, spins.ex_date))

    # ---------- calendar ----------
    cal = pd.DatetimeIndex(sorted(p.loc[p.ticker == 'SPY', 'date'].unique()))
    cw = cal[(cal >= '1995-12-01') & (cal <= '2005-01-31')]
    s = pd.Series(cw)
    per = s.dt.to_period('M')
    me_set = set(s.groupby(per).max().values)
    fs_set = set(s.groupby(per).min().values)
    ts = pd.DataFrame({'session': cw.strftime('%Y-%m-%d'),
                       'is_month_end': [d in me_set for d in cw],
                       'is_first_session_of_month': [d in fs_set for d in cw]})
    write_csv(ts, os.path.join(PACK, 'trading_sessions.csv'))
    month_ends = pd.DatetimeIndex(sorted(me_set))
    me_by_month = {d.strftime('%Y-%m'): d for d in month_ends}
    months_all = sorted(me_by_month)
    sess_idx = {d: i for i, d in enumerate(cal)}

    # ---------- signal schedule ----------
    rows = []
    for m in months_all:
        if not ('1996-12' <= m <= '2004-12'):
            continue
        S = me_by_month[m]
        k = months_all.index(m)
        D = cal[sess_idx[S] + 1]
        rows.append(dict(signal_month=m, signal_date=S.strftime('%Y-%m-%d'),
                         execution_date=D.strftime('%Y-%m-%d'),
                         lookback_B10=me_by_month[months_all[k - 10]].strftime('%Y-%m-%d'),
                         lookback_B11=me_by_month[months_all[k - 11]].strftime('%Y-%m-%d'),
                         lookback_B12=me_by_month[months_all[k - 12]].strftime('%Y-%m-%d'),
                         reference_only=(m == '2004-12')))
    sched = pd.DataFrame(rows)
    write_csv(sched, os.path.join(PACK, 'signal_schedule.csv'))

    # ---------- membership / eligibility ----------
    def members_on(day):
        return sorted(iv.loc[(iv.start <= day) & (iv.end.isna() | (iv.end > day)), 'ticker'])
    spells = {t: g for t, g in iv.groupby('ticker')}
    erows = []
    zero_gap_spells = 0
    for t, g in spells.items():
        g = g.sort_values('start')
        prev_end = g.end.shift(1)
        zero_gap_spells += int(((g.start - prev_end).dt.days <= 0).sum())
    for m in months_all:
        if not ('1996-12' <= m <= '2004-12'):
            continue
        S = me_by_month[m]
        cut = S - pd.Timedelta(days=365)
        for t in members_on(S):
            g = spells[t]
            # continuous membership: the spell covering S must start on or before S-365d.
            # (checked: no ticker has two spells separated by a gap of 0 days, so spells never need merging)
            cov = g[(g.start <= S) & (g.end.isna() | (g.end > S))]
            spell_start = cov.start.min()
            seasoned = bool(len(cov)) and spell_start <= cut
            erows.append(dict(signal_month=m, signal_date=S.strftime('%Y-%m-%d'), ticker=t,
                              member_at_signal=True, spell_start=spell_start.strftime('%Y-%m-%d'),
                              seasoned_365d=seasoned, eligible_final=seasoned,
                              reference_only=(m == '2004-12')))
    elig = pd.DataFrame(erows)
    write_csv_gz(elig, os.path.join(PACK, 'eligibility_by_signal.csv.gz'))

    # ---------- adjusted price index ----------
    p['src'] = p.source.astype(str)
    def base_of(sx):
        b = sx[~sx.str.endswith(('-patch', '-splice'))]
        return b.mode().iloc[0] if len(b) else sx.iloc[0]
    base = p.groupby('ticker').src.apply(base_of)
    p['base'] = p.ticker.map(base)
    p['astr'] = p.base.isin(['tiingo', 'wiki', 'crsp'])
    p['spl'] = p.stock_splits.fillna(1.0).replace(0.0, 1.0)
    def fut(g):
        sp = g.spl.where(g.astr, 1.0)
        return sp[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    p['futsplit'] = p.groupby('ticker', group_keys=False)[['spl', 'astr']].apply(fut)
    p['sa'] = p.close / p.futsplit
    g = p.groupby('ticker')
    p['sa_prev'] = g.sa.shift(1)
    p['adj_prev'] = g.adj_close.shift(1)
    p['prev_date'] = g.date.shift(1)
    r_sa = p.sa / p.sa_prev
    r_adj = p.adj_close / p.adj_prev
    div = p.dividends.fillna(0.0)
    frac = (div / p.futsplit) / p.sa_prev
    is_spin_listed = pd.Series([(t, d) in spin_keys for t, d in zip(p.ticker, p.date)], index=p.index)
    diverge = (div == 0) & ((r_adj / r_sa - 1).abs() > SPIN_DIVERGENCE)
    special = (div > 0) & (frac > SPECIAL_DIST_THRESHOLD)
    event = p.sa_prev.notna() & (is_spin_listed | diverge | special)
    factor = r_sa.where(~event, r_adj)
    factor = factor.where(p.sa_prev.notna(), 1.0)
    if not np.isfinite(factor).all() or (factor <= 0).any():
        sys.exit('non-finite or non-positive daily factor')
    p['factor'] = factor
    p['index'] = p.groupby('ticker').factor.cumprod()
    p['event_kind'] = np.where(~event, '', np.where(is_spin_listed | diverge, 'spin_or_distribution_in_kind', 'special_distribution'))

    ev = p[event & (p.date >= '1994-06-01') & (p.date <= '2005-01-31')]
    ev_out = pd.DataFrame({'ticker': ev.ticker, 'ex_date': ev.date.dt.strftime('%Y-%m-%d'), 'source': ev.source,
                           'series_base': ev.base, 'kind': ev.event_kind,
                           'listed_in_spinoffs_csv': is_spin_listed[ev.index].values,
                           'distribution_frac_of_prior_close': frac[ev.index].round(6).values})
    write_csv(ev_out, os.path.join(PACK, 'adjustment_events.csv'))

    # ---------- rank prices: month-end, 1995-12..2004-12, every member on that month-end ----------
    idx = p.set_index(['ticker', 'date'])
    # rows: every member on each month-end, PLUS the lookback points (B10/B11/B12) of every
    # eligible name at every signal (a name seasoned exactly 365 days can have B12 before its
    # index entry, while its price series already exists).
    need = {}
    for m in months_all:
        if '1995-12' <= m <= '2004-12':
            ME = me_by_month[m]
            for t in members_on(ME):
                need.setdefault(ME, set()).add(t)
    scm = sched.set_index('signal_month')
    for _, r in elig[elig.eligible_final].iterrows():
        srow = scm.loc[r.signal_month]
        for col in ('lookback_B10', 'lookback_B11', 'lookback_B12'):
            need.setdefault(pd.Timestamp(srow[col]), set()).add(r.ticker)
    rrows = []
    for ME in sorted(need):
        for t in sorted(need[ME]):
            if (t, ME) in idx.index:
                r = idx.loc[(t, ME)]
                rrows.append(dict(ticker=t, month_end=ME.strftime('%Y-%m-%d'), rank_price=float(r['index']),
                                  price_source=r['source'], series_base=r['base']))
            else:
                rrows.append(dict(ticker=t, month_end=ME.strftime('%Y-%m-%d'), rank_price=np.nan,
                                  price_source='', series_base=''))
    rp = pd.DataFrame(rrows)
    write_csv_gz(rp, os.path.join(PACK, 'rank_prices_month_end.csv.gz'))

    # ---------- execution daily closes ----------
    ever = sorted(set(elig.loc[elig.eligible_final, 'ticker']))
    lo, hi = pd.Timestamp('1996-12-31'), pd.Timestamp('2005-01-31')
    ex = p[p.ticker.isin(ever) & (p.date >= lo) & (p.date <= hi)]
    exd = pd.DataFrame({'ticker': ex.ticker.values, 'date': ex.date.dt.strftime('%Y-%m-%d').values,
                        'close': ex['index'].values, 'source': ex.source.values})
    # internal gaps: a session inside a series' span with no row is filled with the prior row's
    # adjusted price (carry), source 'carried-gap-fill'. No fill before a series starts or after it ends.
    fills = []
    for t, g in exd.groupby('ticker'):
        ds = set(g.date)
        span = [d.strftime('%Y-%m-%d') for d in cw if min(ds) <= d.strftime('%Y-%m-%d') <= max(ds)]
        for d in span:
            if d not in ds:
                fills.append(dict(ticker=t, date=d, close=np.nan, source='carried-gap-fill'))
    if fills:
        exd = pd.concat([exd, pd.DataFrame(fills)], ignore_index=True)
    exd = exd.sort_values(['ticker', 'date']).reset_index(drop=True)
    exd['close'] = exd.groupby('ticker').close.ffill()
    print('carried gap fills:', len(fills))
    write_csv_gz(exd, os.path.join(PACK, 'execution_daily_closes.csv.gz'))

    # series_info over the full series (not truncated to the window)
    info = []
    last_cal = cal[-1]
    for t in ever:
        x = p[p.ticker == t]
        first, last = x.date.min(), x.date.max()
        g = spells.get(t)
        ended = bool(g is not None and g.end.notna().all())
        delisted = bool(ended and last < last_cal - pd.Timedelta(days=7))
        info.append(dict(ticker=t, first_date=first.strftime('%Y-%m-%d'), last_date=last.strftime('%Y-%m-%d'),
                         delisted_flag=delisted,
                         cash_out_date=last.strftime('%Y-%m-%d') if delisted else ''))
    write_csv(pd.DataFrame(info), os.path.join(PACK, 'series_info.csv'))

    # ---------- manifest ----------
    lines = []
    for f in sorted(EXPECTED):
        lines.append(f'{sha256(RAW + f)}  input:raw/data/{f}')
    lines.append(f'{sha256(spin_path)}  input:ref/spinoffs.csv')
    for f in sorted(os.listdir(PACK)):
        if f == 'PACK_MANIFEST.sha256':
            continue
        lines.append(f'{sha256(os.path.join(PACK, f))}  pack/{f}')
    with open(os.path.join(PACK, 'PACK_MANIFEST.sha256'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')

    # ---------- structural checks (counts only) ----------
    print('zero-gap split spells:', zero_gap_spells)
    print('month-ends in calendar window:', len(month_ends), 'sessions:', len(cw))
    print('signal schedule rows:', len(sched))
    e2 = elig.groupby('signal_month').agg(members=('ticker', 'size'), eligible=('eligible_final', 'sum'))
    print('eligible per signal month: min', int(e2.eligible.min()), 'max', int(e2.eligible.max()), 'signals', len(e2))
    print('rank price rows:', len(rp), 'missing rank price:', int(rp.rank_price.isna().sum()))
    print('execution rows:', len(exd), 'tickers:', exd.ticker.nunique(), 'eligible-ever tickers:', len(ever))
    print('adjustment events 1994-06..2005-01:', len(ev_out), ev_out.kind.value_counts().to_dict())
    print(open(os.path.join(PACK, 'PACK_MANIFEST.sha256')).read())

if __name__ == '__main__':
    main()
