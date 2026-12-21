"""Historical STRUCTURE of the MAS-Panic ledgers (rules of draft v1.1, unchanged in v1.2). Reads closes, membership, junction flags and VIX only.
It never loads open/high/low and never computes a forward return. Output: per signal, its date, episode, ledger flags, number of available controls
and ex-ante 10-session volatility. No ticker, price, return or signal strength is written."""
import sys, json, math, numpy as np, pandas as pd
PANEL, VIXCSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(PANEL, allow_pickle=False)
dates, keys = z['dates'], z['keys']; c = z['c'].copy(); mem, junc = z['member'], z['junction']; T, N = c.shape
i613 = int(np.where(dates == 20070613)[0][0])
for k in ['BBBY', 'IDXX', 'NTES', 'SGEN', 'SIAL', 'SIRI', 'XLNX']: c[i613, int(np.where(keys == k)[0][0])] = np.nan     # A1
def lag(x, k):
    r = np.full_like(x, np.nan, dtype=float); r[k:] = x[:-k]; return r
lr = np.log(c / lag(c, 1))
sig = pd.DataFrame(lr).rolling(60, min_periods=55).std(ddof=1).values          # sigma(s)
sig5 = lag(sig, 5); r5 = c / lag(c, 5) - 1
vix = pd.read_csv(VIXCSV); vmap = dict(zip(vix.DATE.str.replace('-', '').astype(int), vix.CLOSE)); v = np.array([vmap.get(int(d), np.nan) for d in dates])
jwin = np.zeros((T, N), bool)
for k in range(0, 5): jwin[k:] |= junc[:T - k] if k else junc                    # ex-distribution session inside T-4..T
inr = ((dates >= 20070103) & (dates <= 20261112))[:, None]
evaluable = mem & inr & np.isfinite(c) & np.isfinite(lag(c, 5)) & np.isfinite(sig) & (sig > 0) & np.isfinite(sig5) & (sig5 > 0) & ~jwin
wash = evaluable & (r5 <= -2.5 * sig5 * math.sqrt(5))
stress = np.isfinite(v) & (v >= 25.0)
# episodes (section 6 of v1.1): start at first stressed session, end after 20 consecutive calm sessions; missing VIX is neither
ep = np.full(T, -1); eid = -1; active = False; calm = 0; meta = []
for t in range(T):
    if not inr[t, 0]: continue
    if stress[t]:
        if not active: eid += 1; active = True; meta.append(dict(id=eid, start=int(dates[t]), stressed=0))
        calm = 0; ep[t] = eid; meta[eid]['stressed'] += 1; meta[eid]['last_stress'] = int(dates[t])
    elif active and np.isfinite(v[t]):
        calm += 1
        if calm >= 20: active = False; meta[eid]['closed'] = int(dates[t])
S = wash & stress[:, None]
# ledger H: first eligible signal per ticker while flat; a position entered after signal T0 runs T0+1..T0+10, so the next admissible signal is T >= T0+10
H = np.zeros((T, N), bool)
for n in range(N):
    free_from = -1
    for t in np.where(S[:, n])[0]:
        if t >= free_from: H[t, n] = True; free_from = t + 10
# control availability (ex ante): same-date evaluable members that fail the washout, within 0.25 in log sigma(T)
lns = np.log(sig); matched = np.zeros((T, N), bool); nctl = np.zeros((T, N), int)
for t in np.where(H.any(1))[0]:
    e = np.where(H[t])[0]; ct = np.where(evaluable[t] & ~wash[t])[0]
    if len(ct) == 0: continue
    d = np.abs(lns[t, e][:, None] - lns[t, ct][None, :]) <= 0.25
    nctl[t, e] = np.minimum(5, d.sum(1)); matched[t, e] = d.any(1)
blk = np.arange(T) // 20
rows = []
for t in np.where(S.any(1))[0]:
    for n in np.where(S[t])[0]:
        # one row per signal: counts and the ex-ante volatility only. No ticker, no price, no return, no signal strength.
        rows.append(dict(date=int(dates[t]), block=int(blk[t]), episode=int(ep[t]), tk=int(n), H=bool(H[t, n]), matched=bool(matched[t, n]),
                         n_controls=int(nctl[t, n]), s10=float(sig[t, n] * math.sqrt(10))))
R = pd.DataFrame(rows)
for m in meta:
    g = R[R.episode == m['id']]; gh = g[g.H & g.matched]
    m.update(S=int(len(g)), H=int(g.H.sum()), H_matched=int(len(gh)), H_dates=int(gh.date.nunique()), tickers=int(gh.tk.nunique()), qualifying=bool(len(gh) > 0), completed='closed' in m)
json.dump(dict(episodes=meta, signals=[{k: v for k, v in r.items() if k != 'tk'} for r in rows], sessions=int(inr.sum()), stressed_sessions=int((stress & inr[:, 0]).sum())), open(OUT, 'w'))
E = pd.DataFrame(meta)
print('sessions %d, stressed %d, episodes %d, qualifying (>=1 matched H entry) %d' % (inr.sum(), (stress & inr[:, 0]).sum(), len(E), E.qualifying.sum()))
print('ledger S signals %d on %d dates | ledger H entries %d | matched H %d on %d dates | unmatched H %d' % (len(R), R.date.nunique(), R.H.sum(), (R.H & R.matched).sum(), R[R.H & R.matched].date.nunique(), (R.H & ~R.matched).sum()))
print(E[['id', 'start', 'last_stress', 'stressed', 'S', 'H', 'H_matched', 'H_dates', 'tickers', 'qualifying', 'completed']].to_string(index=False))
q = E[E.qualifying]; tot = q.H_matched.sum()
print('\nmatched H entries per qualifying episode: median %d, mean %.0f, max %d | largest episode share %.0f%%, top 3 share %.0f%%' % (q.H_matched.median(), q.H_matched.mean(), q.H_matched.max(), 100 * q.H_matched.max() / tot, 100 * q.H_matched.nlargest(3).sum() / tot))
print('ex-ante 10-session sigma of matched H entries: median %.1f%%, IQR %.1f-%.1f%%' % (100 * R[R.H & R.matched].s10.median(), 100 * R[R.H & R.matched].s10.quantile(.25), 100 * R[R.H & R.matched].s10.quantile(.75)))
# feasibility: from each 1 January start, when are the floors (matched entries / matched dates / qualifying completed episodes) all reached?
hm = R[R.H & R.matched]; feas = []
for floors in ((300, 50, 10), (600, 100, 20)):
    print('\nfloors %d / %d / %d: years needed from a 1 January start (structure only)' % floors)
    for y in range(2007, 2021):
        s = y * 10000 + 101; cum = 0; dts = set(); eps = 0; hit = None
        for m in meta:
            if m['start'] < s or not m.get('completed'): continue
            g = hm[hm.episode == m['id']]
            if len(g) == 0: continue
            cum += len(g); dts |= set(g.date); eps += 1
            if cum >= floors[0] and len(dts) >= floors[1] and eps >= floors[2]: hit = m['closed']; break
        yrs = None if hit is None else round((pd.Timestamp(str(hit)) - pd.Timestamp(str(s))).days / 365.25, 1)
        feas.append(dict(floors=list(floors), start=y, years=yrs, entries=int(cum), dates=len(dts), episodes=eps))
        print('  start %d: %s' % (y, ('%.1f years (entries %d, dates %d, episodes %d)' % (yrs, cum, len(dts), eps)) if hit else 'not reached by 2026-11-12 (entries %d, dates %d, episodes %d)' % (cum, len(dts), eps)))
F = pd.DataFrame(feas); a = F[(F.floors.apply(tuple) == (300, 50, 10))]
print('\n300/50/10 reached within 6 years in %d of %d start years; within 9 years in %d; median %.1f years' % ((a.years <= 6).sum(), len(a), (a.years <= 9).sum(), a.years.median()))
json.dump(feas, open(OUT.replace('.json', '_feasibility.json'), 'w'))
