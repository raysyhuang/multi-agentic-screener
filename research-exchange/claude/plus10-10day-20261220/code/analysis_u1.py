"""U1 analysis: base rates by vol bucket and condition lift vs vol-matched same-date controls. See SPEC.md + AMENDMENTS.md."""
import sys, json, math, csv
import numpy as np, pandas as pd
from scipy.stats import norm
PANEL, VIXCSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
H, SEED, NBOOT, BLOCK = 10, 20261220, 2000, 20
z = np.load(PANEL, allow_pickle=False)
dates, keys = z['dates'], z['keys']
o, h, l, c, v = [z[k].copy() for k in 'ohlcv']; member, junction = z['member'], z['junction']
T, N = c.shape
# A1
i613 = int(np.where(dates == 20070613)[0][0])
for k in ['BBBY', 'IDXX', 'NTES', 'SGEN', 'SIAL', 'SIRI', 'XLNX']:
    n = int(np.where(keys == k)[0][0])
    for m in (o, h, l, c, v): m[i613, n] = np.nan

def fwd(x, k):
    out = np.full_like(x, np.nan, dtype=float); out[:-k] = x[k:]; return out
def lag(x, k):
    out = np.full_like(x, np.nan, dtype=float); out[k:] = x[:-k]; return out

r = c / lag(c, 1) - 1
lr = np.log(c / lag(c, 1))
sig = pd.DataFrame(lr).rolling(60, min_periods=55).std().values           # sigma_d(t)
sig1, sig5 = lag(sig, 1), lag(sig, 5)
ann = sig * math.sqrt(252); s10 = sig * math.sqrt(H)
r5 = c / lag(c, 5) - 1
max21 = pd.DataFrame(r).rolling(21, min_periods=15).max().values
med50 = lag(pd.DataFrame(v).rolling(50, min_periods=40).median().values, 1)
hi252 = pd.DataFrame(c).rolling(252, min_periods=200).max().values
newhigh = np.isfinite(c) & (c >= hi252 - 1e-12)
prior_high = np.zeros((T, N), bool)
for k in range(1, 11): prior_high[k:] |= newhigh[:-k]
# volume validity (A3) and junction-in-window
jf = junction.astype(float)
vol_bad = np.zeros((T, N), bool)
for k in range(0, 61): vol_bad[k:] |= junction[:T - k] if k else junction
junc_fwd = np.zeros((T, N), bool)
for k in range(1, H + 1): junc_fwd[:-k] |= junction[k:]

# forward outcomes
def last_valid_close(hz):
    last = np.full((T, N), np.nan)
    for k in range(1, hz + 1):
        ck = fwd(c, k); last = np.where(np.isfinite(ck), ck, last)
    return last
R10 = last_valid_close(10) / c - 1
R7 = last_valid_close(7) / c - 1
mxh = np.full((T, N), -np.inf)
for k in range(1, H + 1):
    hk = fwd(h, k); mxh = np.where(np.isfinite(hk), np.maximum(mxh, hk), mxh)
touch = mxh >= 1.10 * c

def bracket(tgt, stp):
    """tgt/stp are price levels (T x N). Returns outcome code (1 target, -1 stop, 0 timeout) and P&L."""
    done = np.zeros((T, N), bool); code = np.zeros((T, N)); px = np.full((T, N), np.nan)
    for k in range(1, H + 1):
        O, Hh, Ll = fwd(o, k), fwd(h, k), fwd(l, k)
        ok = np.isfinite(O) & np.isfinite(Hh) & np.isfinite(Ll) & ~done
        gu = ok & (O >= tgt); gd = ok & (O <= stp)
        st = ok & ~gu & ~gd & (Ll <= stp)
        tg = ok & ~gu & ~gd & ~st & (Hh >= tgt)
        px = np.where(gu | gd, O, px); px = np.where(st, stp, px); px = np.where(tg, tgt, px)
        code = np.where(gu | tg, 1, code); code = np.where(gd | st, -1, code)
        done |= gu | gd | st | tg
    pnl = np.where(done, px / c - 1, R10)
    return code, pnl
code_f, pnl_f = bracket(1.10 * c, 0.95 * c)
code_s, pnl_s = bracket(c * (1 + s10), c * (1 - 0.5 * s10))
pnl_s_sig = pnl_s / s10

in_range = ((dates >= 20070103) & (dates <= 20261028))[:, None]
elig = member & np.isfinite(sig) & np.isfinite(c) & np.isfinite(R10) & ~junc_fwd & in_range & ~junction
print('eligible stock-days:', int(elig.sum()), ' dates:', int(elig.any(1).sum()), ' avg names/date: %.1f' % (elig.sum() / elig.any(1).sum()))

vix = pd.read_csv(VIXCSV); vix['d'] = vix['DATE'].str.replace('-', '').astype(int)
vixmap = dict(zip(vix['d'], vix['CLOSE'])); vixv = np.array([vixmap.get(int(d), np.nan) for d in dates])
print('sessions without a VIX close in range:', int((np.isnan(vixv) & in_range[:, 0]).sum()))

Up, Dn = (R10 >= 0.10), (R10 <= -0.10)
Z10 = R10 / s10
METRICS = {'up10': Up.astype(float), 'dn10': Dn.astype(float), 'r10': R10, 'z10': Z10, 'tgt_first': (code_f == 1).astype(float),
           'stop_first': (code_f == -1).astype(float), 'pnl': pnl_f, 'touch10': touch.astype(float)}
blk = (np.arange(T) // BLOCK)
rng = np.random.default_rng(SEED)
tix = np.where(in_range[:, 0])[0]; blocks = np.unique(blk[tix]); NB = len(blocks); bpos = {b: i for i, b in enumerate(blocks)}
draws = rng.integers(0, NB, size=(NBOOT, NB))

def boot_ratio(num_by_block, den_by_block):
    num = num_by_block[draws].sum(1); den = den_by_block[draws].sum(1)
    x = num / np.where(den == 0, np.nan, den)
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)), float(np.nanstd(x))

# ---------- base rates ----------
EDGES = [0, .20, .30, .40, .50, .60, .80, 9]; LABELS = ['<20%', '20-30%', '30-40%', '40-50%', '50-60%', '60-80%', '80%+']
bucket = np.digitize(ann, EDGES[1:-1])            # 0..6
mod_up = norm.sf(0.10 / s10); mod_up7 = norm.sf(0.10 / (sig * math.sqrt(7)))
Up7, Dn7 = (R7 >= 0.10), (R7 <= -0.10)
ti_mat = np.broadcast_to(np.arange(T)[:, None], (T, N))
def base_table(mask_extra=None, label='all'):
    rows = []
    for b in list(range(7)) + ['all']:
        m = elig if b == 'all' else (elig & (bucket == b))
        if mask_extra is not None: m = m & mask_extra
        n = int(m.sum())
        if n == 0: continue
        bb = np.array([bpos[x] for x in blk[ti_mat[m]]])
        def bsum(x): return np.bincount(bb, weights=x, minlength=NB)
        cnt = bsum(np.ones(n))
        up_lo, up_hi, _ = boot_ratio(bsum(Up[m].astype(float)), cnt)
        asym = Up[m].astype(float) - Dn[m].astype(float); as_lo, as_hi, _ = boot_ratio(bsum(asym), cnt)
        r_lo, r_hi, _ = boot_ratio(bsum(R10[m]), cnt)
        rows.append(dict(bucket=LABELS[b] if b != 'all' else 'All', n=n, share=n / int(elig.sum() if mask_extra is None else (elig & mask_extra).sum()),
                         mean_ann_vol=float(np.mean(ann[m])), p_up10=float(Up[m].mean()), p_up10_lo=up_lo, p_up10_hi=up_hi,
                         p_dn10=float(Dn[m].mean()), model_up10=float(mod_up[m].mean()),
                         asym=float(asym.mean()), asym_lo=as_lo, asym_hi=as_hi,
                         mean_r10=float(R10[m].mean()), mean_r10_lo=r_lo, mean_r10_hi=r_hi, median_r10=float(np.median(R10[m])),
                         p_touch10=float(touch[m].mean()),
                         f_tgt=float((code_f[m] == 1).mean()), f_stop=float((code_f[m] == -1).mean()), f_time=float((code_f[m] == 0).mean()), f_pnl=float(pnl_f[m].mean()),
                         s_tgt=float((code_s[m] == 1).mean()), s_stop=float((code_s[m] == -1).mean()), s_time=float((code_s[m] == 0).mean()), s_pnl_sigma=float(np.mean(pnl_s_sig[m])),
                         p_up7=float(Up7[m].mean()), p_dn7=float(Dn7[m].mean()), model_up7=float(mod_up7[m].mean())))
    return rows
res = {'meta': dict(universe='Nasdaq-100 point-in-time members', first=int(dates[tix][0]), last=int(dates[tix][-1]), eligible=int(elig.sum()),
                    n_dates=int(elig.any(1).sum()), nboot=NBOOT, block=BLOCK, seed=SEED)}
res['base'] = base_table()
yr = (dates // 10000)[:, None]
res['base_h1'] = base_table(yr <= 2016, 'h1'); res['base_h2'] = base_table(yr >= 2017, 'h2')
res['base_vix_hi'] = base_table((vixv >= 25)[:, None]); res['base_vix_lo'] = base_table((vixv < 25)[:, None])

# AUC of vol as a score for Up10 and Dn10 (descriptive)
def auc(score, y):
    order = np.argsort(score, kind='mergesort'); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]; _, inv, cnts = np.unique(s_sorted, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnts); avg = (csum - (cnts - 1) / 2.0); ranks[order] = avg[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
res['auc'] = dict(up10=auc(ann[elig], Up[elig]), dn10=auc(ann[elig], Dn[elig]))
# calibration deciles of model P
mp = mod_up[elig]; q = np.quantile(mp, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(q, mp, side='right') - 1, 0, 9)
res['calib'] = [dict(decile=int(d + 1), model=float(mp[dec == d].mean()), up=float(Up[elig][dec == d].mean()), dn=float(Dn[elig][dec == d].mean()),
                     vol=float(ann[elig][dec == d].mean())) for d in range(10)]
# names per date with Up10
cnt_up = (Up & elig).sum(1)[tix]; n_el = elig.sum(1)[tix]; good = n_el > 0
res['per_date'] = dict(mean=float(cnt_up[good].mean()), median=float(np.median(cnt_up[good])), p90=float(np.percentile(cnt_up[good], 90)),
                       max=int(cnt_up[good].max()), share_zero=float((cnt_up[good] == 0).mean()), mean_names=float(n_el[good].mean()))
by_year = []
for y in range(2007, 2027):
    m = (dates[tix] // 10000 == y) & good
    if m.any(): by_year.append(dict(year=y, p_up10=float(cnt_up[m].sum() / n_el[m].sum()), p_dn10=float(((Dn & elig).sum(1)[tix][m]).sum() / n_el[m].sum()),
                                    med_vol=float(np.nanmedian(ann[tix][m][elig[tix][m]]))))
res['by_year'] = by_year

# ---------- conditions ----------
def top_k_rows(score, k, positive=True):
    out = np.zeros((T, N), bool)
    for t in tix:
        e = np.where(elig[t] & np.isfinite(score[t]))[0]
        if len(e) == 0: continue
        kk = k if isinstance(k, int) else int(math.ceil(len(e) * k))
        top = e[np.argsort(-score[t, e], kind='mergesort')[:kk]]
        if positive: top = top[score[t, top] > 0]
        out[t, top] = True
    return out
volspike = np.isfinite(v) & np.isfinite(med50) & (v >= 2.5 * med50) & ~vol_bad
COND = {
    'G1': ('Daily gainers list (top 5 by 1-day return)', top_k_rows(r, 5)),
    'G2': ('Ten-percent day (1-day return >= +10%)', np.isfinite(r) & (r >= 0.10)),
    'G3': ('Weekly gainers list (top 5 by 5-day return)', top_k_rows(r5, 5)),
    'M1': ('MAX: top decile by biggest 1-day gain in 21 sessions', top_k_rows(max21, 0.10, positive=False)),
    'V1': ('Volume spike, quiet price', volspike & (np.abs(r) <= 1.0 * sig1)),
    'V2': ('Volume spike with price pop (>= +2 sigma)', volspike & (r >= 2.0 * sig1)),
    'V3': ('Volume spike with price drop (<= -2 sigma)', volspike & (r <= -2.0 * sig1)),
    'W1': ('Washout: 5-day drop of 2.5 sigma or more', np.isfinite(r5) & (r5 <= -2.5 * sig5 * math.sqrt(5))),
    'H1': ('Fresh 52-week closing high', newhigh & ~prior_high & np.isfinite(hi252)),
}
COND['W1s'] = ('Washout while VIX >= 25', COND['W1'][1] & (vixv >= 25)[:, None])
COND['W1c'] = ('Washout while VIX < 25', COND['W1'][1] & (vixv < 25)[:, None])
lnv = np.log(ann)
uni_mean = {m: np.array([np.nanmean(np.where(elig[t], X[t], np.nan)) if elig[t].any() else np.nan for t in range(T)]) for m, X in METRICS.items()}
cond_rows = []; ev_dump = []
for cid, (name, flag) in COND.items():
    base_flag = COND['W1'][1] if cid in ('W1s', 'W1c') else flag     # controls must not be washouts either
    ev = flag & elig
    E = {m: [] for m in METRICS}; C = {m: [] for m in METRICS}; U = {m: [] for m in METRICS}
    ev_t = []; ev_vol = []; dropped = 0
    for t in np.where(ev.any(1))[0]:
        e = np.where(ev[t])[0]; ct = np.where(elig[t] & ~base_flag[t])[0]
        if len(ct) == 0: dropped += len(e); continue
        dist = np.abs(lnv[t, e][:, None] - lnv[t, ct][None, :])
        order = np.argsort(dist, axis=1, kind='mergesort')[:, :5]
        for j, n in enumerate(e):
            sel = order[j][dist[j, order[j]] <= 0.25]
            if len(sel) == 0: dropped += 1; continue
            cs = ct[sel]
            for m, X in METRICS.items():
                E[m].append(X[t, n]); C[m].append(X[t, cs].mean()); U[m].append(uni_mean[m][t])
            ev_t.append(t); ev_vol.append(ann[t, n])
    n_ev = len(ev_t)
    if n_ev == 0: continue
    ev_t = np.array(ev_t); bb = np.array([bpos[x] for x in blk[ev_t]]); cnt = np.bincount(bb, minlength=NB).astype(float)
    row = dict(id=cid, name=name, n=n_ev, n_dates=int(len(np.unique(ev_t))), dropped=int(dropped), mean_ann_vol=float(np.mean(ev_vol)))
    half = (dates[ev_t] // 10000 <= 2016)
    for m in METRICS:
        e_, c_, u_ = np.array(E[m]), np.array(C[m]), np.array(U[m]); d_ = e_ - c_
        lo, hi, se = boot_ratio(np.bincount(bb, weights=d_, minlength=NB), cnt)
        row[m] = dict(event=float(e_.mean()), control=float(c_.mean()), universe=float(np.nanmean(u_)), diff=float(d_.mean()), lo=lo, hi=hi,
                      t=float(d_.mean() / se) if se > 0 else None,
                      diff_h1=float(d_[half].mean()) if half.any() else None, diff_h2=float(d_[~half].mean()) if (~half).any() else None)
    row['n_h1'] = int(half.sum()); row['n_h2'] = int((~half).sum())
    cond_rows.append(row)
    print('%-4s n=%6d dates=%5d dropped=%4d vol=%.0f%% | up10 ev %.1f%% ctl %.1f%% uni %.1f%% | r10 diff %+.2f%% [%+.2f,%+.2f] t=%.1f (h1 %+.2f, h2 %+.2f) | dn10 ev %.1f%% ctl %.1f%% | tgt ev %.1f%% ctl %.1f%%' % (
        cid, n_ev, row['n_dates'], dropped, 100 * row['mean_ann_vol'], 100 * row['up10']['event'], 100 * row['up10']['control'], 100 * row['up10']['universe'],
        100 * row['r10']['diff'], 100 * row['r10']['lo'], 100 * row['r10']['hi'], row['r10']['t'], 100 * row['r10']['diff_h1'], 100 * row['r10']['diff_h2'],
        100 * row['dn10']['event'], 100 * row['dn10']['control'], 100 * row['tgt_first']['event'], 100 * row['tgt_first']['control']))
res['conditions'] = cond_rows
json.dump(res, open(OUT, 'w'), indent=1)
print('\nBASE RATES (U1)')
print('bucket    n      share  vol   P(up10) [95%% CI]      P(dn10) model  asym[CI]            meanR10  touch  | 10/5: tgt stop time pnl | sigma: tgt stop time pnl(s) | 7d up dn model')
for b in res['base']:
    print('%-7s %7d %5.1f%% %4.0f%%  %5.1f%% [%4.1f,%4.1f]  %5.1f%% %5.1f%%  %+5.1f[%+5.1f,%+5.1f]  %+5.2f%% %5.1f%% | %4.1f %4.1f %4.1f %+5.2f%% | %4.1f %4.1f %4.1f %+5.3f | %4.1f %4.1f %4.1f' % (
        b['bucket'], b['n'], 100 * b['share'], 100 * b['mean_ann_vol'], 100 * b['p_up10'], 100 * b['p_up10_lo'], 100 * b['p_up10_hi'], 100 * b['p_dn10'], 100 * b['model_up10'],
        100 * b['asym'], 100 * b['asym_lo'], 100 * b['asym_hi'], 100 * b['mean_r10'], 100 * b['p_touch10'],
        100 * b['f_tgt'], 100 * b['f_stop'], 100 * b['f_time'], 100 * b['f_pnl'], 100 * b['s_tgt'], 100 * b['s_stop'], 100 * b['s_time'], b['s_pnl_sigma'],
        100 * b['p_up7'], 100 * b['p_dn7'], 100 * b['model_up7']))
print('AUC of volatility as a score:', res['auc']); print('per date:', res['per_date'])
