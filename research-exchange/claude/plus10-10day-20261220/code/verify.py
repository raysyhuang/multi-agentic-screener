"""Independent second implementation (long format, per-ticker pandas) of selected U1 numbers, plus placebo and post-hoc robustness."""
import sys, json, math
import numpy as np, pandas as pd
PANEL, VIXCSV, RES, OUTJ = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
DUMP = {}
z = np.load(PANEL, allow_pickle=False); dates, keys = z['dates'], z['keys']
ref = json.load(open(RES))
frames = []
for n, k in enumerate(keys):
    df = pd.DataFrame({'d': dates, 'o': z['o'][:, n], 'h': z['h'][:, n], 'l': z['l'][:, n], 'c': z['c'][:, n], 'v': z['v'][:, n], 'mem': z['member'][:, n], 'junc': z['junction'][:, n]})
    if k in ('BBBY', 'IDXX', 'NTES', 'SGEN', 'SIAL', 'SIRI', 'XLNX'): df.loc[df.d == 20070613, ['o', 'h', 'l', 'c', 'v']] = np.nan
    df['k'] = k
    df['r'] = df.c / df.c.shift(1) - 1
    df['sig'] = np.log(df.c / df.c.shift(1)).rolling(60, min_periods=55).std()
    df['r5'] = df.c / df.c.shift(5) - 1
    df['sig5'] = df.sig.shift(5)
    last = pd.Series(np.nan, index=df.index); jf = pd.Series(False, index=df.index)
    for j in range(1, 11):
        cj = df.c.shift(-j); last = cj.where(cj.notna(), last); jf = jf | df.junc.shift(-j, fill_value=False)
    df['r10'] = last / df.c - 1; df['jf'] = jf
    frames.append(df)
X = pd.concat(frames, ignore_index=True)
X = X[(X.d >= 20070103) & (X.d <= 20261028) & X.mem & X.sig.notna() & X.c.notna() & X.r10.notna() & ~X.jf & ~X.junc].copy()
X['ann'] = X.sig * math.sqrt(252); X['up'] = X.r10 >= 0.10; X['dn'] = X.r10 <= -0.10; X['lnv'] = np.log(X.ann)
vix = pd.read_csv(VIXCSV); vix['d'] = vix.DATE.str.replace('-', '').astype(int); X = X.merge(vix[['d', 'CLOSE']].rename(columns={'CLOSE': 'vix'}), on='d', how='left')
print('second engine eligible stock-days: %d (first engine %d)' % (len(X), ref['meta']['eligible']))
b = X[(X.ann >= .40) & (X.ann < .50)]
r0 = [x for x in ref['base'] if x['bucket'] == '40-50%'][0]
print('40-50%% bucket: n %d vs %d | P(up10) %.4f vs %.4f | P(dn10) %.4f vs %.4f' % (len(b), r0['n'], b.up.mean(), r0['p_up10'], b.dn.mean(), r0['p_dn10']))
a0 = [x for x in ref['base'] if x['bucket'] == 'All'][0]
print('all: P(up10) %.4f vs %.4f | mean R10 %.5f vs %.5f' % (X.up.mean(), a0['p_up10'], X.r10.mean(), a0['mean_r10']))

def lift(flag, base_flag=None, label=''):
    """controls: ALL same-date eligible non-flagged names within the 0.25 log-vol caliper (not nearest-5)"""
    base_flag = flag if base_flag is None else base_flag
    rows = []
    for d, g in X.groupby('d', sort=False):
        f = flag.loc[g.index].values
        if not f.any(): continue
        ev = g[f]; ct = g[~base_flag.loc[g.index].values]
        if len(ct) == 0: continue
        dist = np.abs(ev.lnv.values[:, None] - ct.lnv.values[None, :]) <= 0.25
        for i in range(len(ev)):
            m = dist[i]
            if not m.any(): continue
            rows.append((d, ev.r10.values[i], ct.r10.values[m].mean(), ev.up.values[i], ct.up.values[m].mean(), ev.dn.values[i], ct.dn.values[m].mean()))
    R = pd.DataFrame(rows, columns=['d', 'e', 'c', 'eu', 'cu', 'ed', 'cd'])
    return R
def show(R, label, refid=None):
    s = '%-34s n=%6d  up10 ev %.1f%% ctl %.1f%%  dn10 ev %.1f%% ctl %.1f%%  R10 diff %+.2f%%' % (label, len(R), 100 * R.eu.mean(), 100 * R.cu.mean(), 100 * R.ed.mean(), 100 * R.cd.mean(), 100 * (R.e - R.c).mean())
    if refid:
        rr = [x for x in ref['conditions'] if x['id'] == refid][0]
        s += '   | first engine: n=%d up10 ev %.1f%% ctl %.1f%% R10 diff %+.2f%%' % (rr['n'], 100 * rr['up10']['event'], 100 * rr['up10']['control'], 100 * rr['r10']['diff'])
    print(s)
g2 = X.r >= 0.10
show(lift(g2), 'G2 ten-percent day', 'G2')
w1 = X.r5 <= -2.5 * X.sig5 * math.sqrt(5)
Rs = lift(w1 & (X.vix >= 25), w1); show(Rs, 'W1s washout, VIX>=25', 'W1s')
Rc = lift(w1 & (X.vix < 25), w1); show(Rc, 'W1c washout, VIX<25', 'W1c')
# placebo: 5 random eligible names per date
rng = np.random.default_rng(1)
pl = pd.Series(False, index=X.index)
for d, g in X.groupby('d', sort=False):
    pl.loc[rng.choice(g.index.values, size=min(5, len(g)), replace=False)] = True
Rp = lift(pl); show(Rp, 'PLACEBO 5 random names per date')
DUMP['placebo'] = dict(n=int(len(Rp)), up_event=float(Rp.eu.mean()), up_control=float(Rp.cu.mean()), r10_diff=float((Rp.e - Rp.c).mean()))
DUMP['second_engine'] = dict(eligible=int(len(X)), w1s_r10_diff=float((Rs.e - Rs.c).mean()), w1c_r10_diff=float((Rc.e - Rc.c).mean()))
print('\nPOST-HOC robustness of the washout split (not in the spec):')
Rs['y'] = Rs.d // 10000
ep = Rs.groupby('y').apply(lambda t: pd.Series(dict(n=len(t), dates=t.d.nunique(), diff=100 * (t.e - t.c).mean(), up_ev=100 * t.eu.mean(), up_ct=100 * t.cu.mean())), include_groups=False)
print(ep.round(2).to_string())
DUMP['w1s_by_year'] = [dict(year=int(y), n=int(r.n), dates=int(r.dates), r10_diff=float(r['diff']) / 100, up_event=float(r.up_ev) / 100, up_control=float(r.up_ct) / 100) for y, r in ep.iterrows()]
print('W1s excluding 2008-2009 and 2020: n=%d  R10 diff %+.2f%%' % (len(Rs[~Rs.y.isin([2008, 2009, 2020])]), 100 * (Rs[~Rs.y.isin([2008, 2009, 2020])].e - Rs[~Rs.y.isin([2008, 2009, 2020])].c).mean()))
for sg in (2.0, 2.5, 3.0):
    ws = X.r5 <= -sg * X.sig5 * math.sqrt(5)
    for lo, hi, lab in ((0, 20, 'VIX<20'), (20, 25, '20-25'), (25, 30, '25-30'), (30, 999, 'VIX>=30')):
        R = lift(ws & (X.vix >= lo) & (X.vix < hi), ws)
        DUMP.setdefault('grid', []).append(dict(drop='%.1f sigma' % sg, vix=lab.replace('VIX', 'VIX ').replace('>=', '30+ ').replace('VIX 30+ 30', '30+').replace('VIX <20', 'under 20'), drop_sigma=sg, vix_lo=lo, n=int(len(R)), r10_diff=float((R.e - R.c).mean()), up_event=float(R.eu.mean()), up_control=float(R.cu.mean())))
        print('  drop >= %.1f sigma, %-8s n=%5d  R10 diff %+.2f%%  up10 ev %.1f%% ctl %.1f%%' % (sg, lab, len(R), 100 * (R.e - R.c).mean(), 100 * R.eu.mean(), 100 * R.cu.mean()))

json.dump(DUMP, open(OUTJ, 'w'), indent=1)
