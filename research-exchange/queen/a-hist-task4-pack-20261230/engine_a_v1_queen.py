#!/usr/bin/env python3
"""Queen Engine 1 for A-hist, policy A-v1.0 (PREREG 2026-12-05, signed). SEALED OUTPUTS.

Reads only the frozen pack, verifies PACK_MANIFEST.sha256 first, and writes only to engine1_sealed/.
Prints nothing except a completion line with no numbers. See SPEC_AHIST.md for every rule.
"""
import hashlib, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, 'pack')
OUT = os.path.join(HERE, 'engine1_sealed')
C = 0.0025
K = 20
H = 12
SEED = 20261205
DRAWS = 10000
BLOCK = 12

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def verify_manifest():
    roots = {'input:raw/data/': '/workspace/a-hist-vetting-20261230/raw/data/', 'input:ref/': os.path.join(HERE, 'ref') + '/'}
    n = 0
    for line in open(os.path.join(PACK, 'PACK_MANIFEST.sha256')):
        h, f = line.split()
        if f.startswith('pack/'):
            fp = os.path.join(HERE, f)
        else:
            pre = [k for k in roots if f.startswith(k)][0]
            fp = roots[pre] + f[len(pre):]
        if sha256(fp) != h:
            sys.exit('MANIFEST MISMATCH')
        n += 1
    return n

class Series:
    def __init__(self, ex, info):
        self.px = {}
        for t, g in ex.groupby('ticker'):
            self.px[t] = dict(zip(g.date, g.close))
        self.last = dict(zip(info.ticker, info.last_date))
    def at(self, t, d):
        """price on date d, or None if the series has ended before d (cash-out at last close)."""
        v = self.px.get(t, {}).get(d)
        return v

def solve_fee(E0, targets_fn, current, names_all):
    """Fixed point: Ep = E0 - c * sum |T_i - h_i|. targets_fn(Ep) -> dict ticker->target value."""
    Ep = E0
    for _ in range(200):
        T = targets_fn(Ep)
        traded = sum(abs(T.get(t, 0.0) - current.get(t, 0.0)) for t in names_all)
        new = E0 - C * traded
        if abs(new - Ep) < 1e-15:
            Ep = new
            break
        Ep = new
    return Ep, targets_fn(Ep)

def run_tranche(kind, off, ctx):
    """kind: 'A' top-20 or 'EW' all eligible. Returns dict month_end -> value, plus picks."""
    sessions = ctx['sessions']
    month_end_of = ctx['month_end_of']
    exec_of_month = ctx['exec_of_month']       # holding month -> execution date
    signal_of_month = ctx['signal_of_month']   # holding month -> signal month
    hold_months = ctx['hold_months']           # 1997-01 .. 2004-12
    ser = ctx['ser']
    picks_log = ctx['picks']
    cash = 1.0
    shares = {}
    values_me = {}
    start = '1996-12-31'
    # rebalance holding-month indices for this tranche: 0 and every j with (j - off) % 12 == 0
    reb_idx = set([0] + [j for j in range(1, len(hold_months)) if (j - off) % H == 0])
    exec_dates = {exec_of_month[hold_months[j]]: j for j in reb_idx}
    last_price = {}
    for d in sessions:
        if d < start:
            continue
        if d > '2004-12-31':
            break
        # 1. cash-out names whose series has ended before d
        for t in list(shares):
            if ser.at(t, d) is None:
                if d > ser.last[t]:
                    cash += shares.pop(t) * last_price[t]
                else:
                    raise RuntimeError('missing price inside series')
        # 2. rebalance at execution close
        if d in exec_dates:
            j = exec_dates[d]
            sm = signal_of_month[hold_months[j]]
            names = ctx['selection'](kind, sm)
            if kind == 'A' and off == 0:
                picks_log.append((sm, names))
            current = {t: shares[t] * ser.at(t, d) for t in shares}
            E0 = cash + sum(current.values())
            buyable = [t for t in names if ser.at(t, d) is not None]
            N = len(names)
            if N == 0:
                raise RuntimeError('empty selection')
            allt = set(current) | set(buyable)
            Ep, T = solve_fee(E0, lambda e: {t: e / N for t in buyable}, current, allt)
            shares = {t: T[t] / ser.at(t, d) for t in buyable}
            cash = E0 - C * sum(abs(T.get(t, 0.0) - current.get(t, 0.0)) for t in allt) - sum(T.values())
            # numerical: cash equals Ep - invested
            cash = Ep - sum(T.values())
        for t in shares:
            last_price[t] = ser.at(t, d)
        # 3. month-end mark
        if d in month_end_of:
            v = cash + sum(shares[t] * ser.at(t, d) for t in shares)
            if d == '2004-12-31':
                v = cash + sum(shares[t] * ser.at(t, d) for t in shares) * (1 - C)
            values_me[d] = v
    return values_me

def composite(kind, ctx):
    paths = [run_tranche(kind, off, ctx) for off in range(H)]
    keys = sorted(paths[0])
    return keys, [sum(p[k] for p in paths) / H for k in keys]

def max_dd(vals):
    peak = vals[0]
    mdd = 0.0
    for v in vals:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    return mdd

def block_bootstrap_lb(x, seed=SEED, draws=DRAWS, block=BLOCK):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    n = len(x)
    nblocks = int(np.ceil(n / block))
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, n - block + 1, size=nblocks)
        sample = np.concatenate([x[s:s + block] for s in starts])[:n]
        means[i] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def main():
    os.makedirs(OUT, exist_ok=True)
    verify_manifest()
    ts = pd.read_csv(os.path.join(PACK, 'trading_sessions.csv'))
    sched = pd.read_csv(os.path.join(PACK, 'signal_schedule.csv'))
    elig = pd.read_csv(os.path.join(PACK, 'eligibility_by_signal.csv.gz'))
    rp = pd.read_csv(os.path.join(PACK, 'rank_prices_month_end.csv.gz'))
    ex = pd.read_csv(os.path.join(PACK, 'execution_daily_closes.csv.gz'))
    info = pd.read_csv(os.path.join(PACK, 'series_info.csv'))

    sessions = ts.session.tolist()
    month_ends = set(ts.loc[ts.is_month_end, 'session'])
    hold_months = pd.period_range('1997-01', '2004-12', freq='M').strftime('%Y-%m').tolist()
    exec_of_month, signal_of_month = {}, {}
    for hm in hold_months:
        prev = (pd.Period(hm, freq='M') - 1).strftime('%Y-%m')
        row = sched[sched.signal_month == prev].iloc[0]
        exec_of_month[hm] = row.execution_date
        signal_of_month[hm] = prev
    sched_ix = sched.set_index('signal_month')
    price = rp.set_index(['ticker', 'month_end']).rank_price
    elig_by = {m: sorted(g.loc[g.eligible_final, 'ticker']) for m, g in elig.groupby('signal_month')}

    rank_cache = {}
    def ranked(sm):
        if sm in rank_cache:
            return rank_cache[sm]
        s = sched_ix.loc[sm]
        S = s.signal_date
        names = elig_by[sm]
        ranks = {t: [] for t in names}
        for col in ('lookback_B10', 'lookback_B11', 'lookback_B12'):
            B = s[col]
            vals = []
            for t in names:
                pS = price.get((t, S), np.nan)
                pB = price.get((t, B), np.nan)
                if pd.notna(pS) and pd.notna(pB):
                    vals.append((-(pS / pB - 1), t))
            vals.sort()
            for j, (_, t) in enumerate(vals):
                ranks[t].append(j)
        scored = sorted((sum(v) / 3, t) for t, v in ranks.items() if len(v) == 3)
        rank_cache[sm] = (scored, names)
        return rank_cache[sm]

    errors = {'unranked_eligible': 0}
    def selection(kind, sm):
        scored, names = ranked(sm)
        if len(scored) != len(names):
            errors['unranked_eligible'] += len(names) - len(scored)
        if kind == 'A':
            return [t for _, t in scored[:K]]
        return list(names)

    ser = Series(ex, info)
    picks = []
    ctx = dict(sessions=sessions, month_end_of=month_ends, exec_of_month=exec_of_month,
               signal_of_month=signal_of_month, hold_months=hold_months, ser=ser, picks=picks, selection=selection)
    keys_a, va = composite('A', ctx)
    keys_b, vb = composite('EW', ctx)
    assert keys_a == keys_b

    # picks file: signals 1996-12 .. 2004-11 (the 96 signals that open holding months), plus 2004-12 reference
    rows = []
    for sm in sched.signal_month.tolist():   # every signal 1996-12 .. 2004-11, plus 2004-12 for reference
        for i, t in enumerate(selection('A', sm)):
            rows.append(dict(signal_month=sm, rank=i + 1, ticker=t))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'picks_by_signal.csv'), index=False, lineterminator='\n')

    # monthly returns: month-end values; the first point is 1996-12-31 (all cash = 1)
    me_dates = [d for d in keys_a if '1996-12-31' <= d <= '2004-12-31']
    ia = [va[keys_a.index(d)] for d in me_dates]
    ib = [vb[keys_b.index(d)] for d in me_dates]
    out = []
    for j in range(1, len(me_dates)):
        ra = ia[j] / ia[j - 1] - 1
        rb = ib[j] / ib[j - 1] - 1
        out.append(dict(holding_month=me_dates[j][:7], month_end=me_dates[j], rule_a_net=ra, ew_eligible_net=rb, active=ra - rb))
    mr = pd.DataFrame(out)
    mr.to_csv(os.path.join(OUT, 'monthly_returns.csv'), index=False, lineterminator='\n', float_format='%.12g')

    act = mr.active.values
    mean_act = float(act.mean())
    lb, ub = block_bootstrap_lb(act)
    dd_a = max_dd(ia)
    dd_b = max_dd(ib)
    g1 = bool(mean_act > 0 and lb > 0)
    g3 = bool(dd_a >= dd_b - 0.10)
    if mean_act <= 0:
        verdict = 'FAIL'
    elif g1 and g3:
        verdict = 'UNPROVEN_PENDING_POOLED_T'   # gate 2 needs the already-seen 2005-2024 active series, not in this pack
    else:
        verdict = 'UNPROVEN'
    summary = dict(policy_id='A-v1.0', window=['1997-01', '2004-12'], months=int(len(mr)),
                   mean_active_monthly=mean_act, bootstrap_lb_95=lb, bootstrap_ub_95=ub,
                   bootstrap=dict(type='moving block', block_months=BLOCK, draws=DRAWS, seed=SEED),
                   mdd_rule_month_end=dd_a, mdd_benchmark_month_end=dd_b,
                   gate1_mean_positive_and_lb_positive=g1, gate2_pooled_t='NOT_EVALUATED_NEEDS_2005_2024',
                   gate3_drawdown=g3, verdict=verdict,
                   unranked_eligible_count=errors['unranked_eligible'],
                   pack_manifest_sha256=sha256(os.path.join(PACK, 'PACK_MANIFEST.sha256')))
    with open(os.path.join(OUT, 'summary_gates.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('engine finished; sealed outputs written')

if __name__ == '__main__':
    main()
