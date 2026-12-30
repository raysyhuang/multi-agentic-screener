#!/usr/bin/env python3
"""Engine 2 for A-hist, policy A-v1.0 (Claude, 2026-12-30).

Written from claude/prereg-20261205/PREREG.md and queen/a-hist-task4-pack-20261230/SPEC_AHIST.md
only. Queen's engine_a_v1_queen.py was not read. Reads the rebuilt pack, writes sealed outputs,
prints structural counts and file hashes only: no return, no pick, no gate verdict.

Usage: engine_a_v1_claude.py <pack_dir> <sealed_out_dir>
"""
import sys, os, json, math, hashlib, gzip, io
import numpy as np
import pandas as pd

C = 0.0025
TOP = 20
NTR = 12


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main(pack, out):
    os.makedirs(out, exist_ok=True)
    sched = pd.read_csv(os.path.join(pack, 'signal_schedule.csv'), dtype=str)
    elig = pd.read_csv(os.path.join(pack, 'eligibility_by_signal.csv.gz'), dtype=str, keep_default_na=False)
    rp = pd.read_csv(os.path.join(pack, 'rank_prices_month_end.csv.gz'), dtype={'ticker': str, 'month_end': str},
                     keep_default_na=False, na_values=[''])
    ex = pd.read_csv(os.path.join(pack, 'execution_daily_closes.csv.gz'), dtype={'ticker': str, 'date': str},
                     keep_default_na=False, na_values=[''])
    sess = pd.read_csv(os.path.join(pack, 'trading_sessions.csv'), dtype=str)

    elig = elig[elig.eligible_final == 'True']
    elig_by_month = {m: sorted(g.ticker) for m, g in elig.groupby('signal_month')}
    rank_price = {(t, d): float(v) for t, d, v in zip(rp.ticker, rp.month_end, rp.rank_price)}

    # execution price lookup and last date per ticker
    px = {}
    last_date = {}
    for t, g in ex.groupby('ticker', sort=False):
        d = dict(zip(g.date, g.close.astype(float)))
        px[t] = d
        last_date[t] = max(d)
    sessions = list(sess.session)
    sess_window = [d for d in sessions if '1996-12-31' <= d <= '2004-12-31']
    month_ends = [d for d, f in zip(sess.session, sess.is_month_end) if f == 'True' and '1996-12-31' <= d <= '2004-12-31']
    assert len(month_ends) == 97, len(month_ends)

    sched = sched.sort_values('signal_month').reset_index(drop=True)
    assert len(sched) == 97

    # ---------- ranking ----------
    unranked = 0
    picks = {}      # signal_month -> list of 20 tickers in order
    for _, r in sched.iterrows():
        m, S = r.signal_month, r.signal_date
        names = elig_by_month[m]
        rets = {}
        ok = []
        for t in names:
            try:
                ps = rank_price[(t, S)]
                pb = [rank_price[(t, r['lookback_B%d' % w])] for w in (10, 11, 12)]
            except KeyError:
                unranked += 1
                continue
            if not (np.isfinite(ps) and all(np.isfinite(pb))):
                unranked += 1
                continue
            rets[t] = [ps / b - 1.0 for b in pb]
            ok.append(t)
        score = {t: 0.0 for t in ok}
        for k in range(3):
            order = sorted(ok, key=lambda t: (-rets[t][k], t))
            for pos, t in enumerate(order):
                score[t] += pos
        final = sorted(ok, key=lambda t: (score[t] / 3.0, t))
        picks[m] = final[:TOP]

    # ---------- portfolio engine ----------
    exec_of_month = {}   # holding month index j -> (execution_date, signal_month)
    hold_rows = sched[sched.reference_only != 'True'].reset_index(drop=True)
    assert len(hold_rows) == 96
    for j, r in hold_rows.iterrows():
        exec_of_month[j] = (r.execution_date, r.signal_month)
    exec_dates = {v[0]: j for j, v in exec_of_month.items()}

    def price_on(t, d):
        return px.get(t, {}).get(d)

    def run(select):
        """select(signal_month) -> list of names. Returns month-end composite values (97)."""
        cash = [1.0 / NTR] * NTR
        hold = [dict() for _ in range(NTR)]      # ticker -> shares (in units of P)
        counts = dict(not_bought=0, cashed_out=0, rebalances=0)

        def settle_ended(k, d):
            # names whose series ended before d become cash at their last price, no fee
            for t in [t for t in hold[k] if last_date[t] < d]:
                cash[k] += hold[k].pop(t) * px[t][last_date[t]]
                counts['cashed_out'] += 1

        def rebalance(k, d, names):
            settle_ended(k, d)
            h = {t: sh * px[t][d] for t, sh in hold[k].items()}
            E0 = cash[k] + sum(h.values())
            N = len(names)
            buyable = [t for t in names if price_on(t, d) is not None]
            counts['not_bought'] += N - len(buyable)
            bset = set(buyable)
            union = sorted(set(h) | bset)
            Ep = E0
            for _ in range(10000):
                T = Ep / N
                traded = sum(abs((T if t in bset else 0.0) - h.get(t, 0.0)) for t in union)
                new = E0 - C * traded
                if abs(new - Ep) < 1e-15:
                    Ep = new
                    break
                Ep = new
            T = Ep / N
            hold[k] = {t: T / px[t][d] for t in buyable}
            cash[k] = Ep - T * len(buyable)
            counts['rebalances'] += 1

        def value(k, d):
            v = cash[k]
            for t, sh in hold[k].items():
                dd = d if last_date[t] >= d else last_date[t]
                v += sh * px[t][dd]
            return v

        values = {'1996-12-31': 1.0}
        for d in sess_window:
            if d in exec_dates:
                j = exec_dates[d]
                names = select(exec_of_month[j][1])
                for k in range(NTR):
                    if j == 0 or (j >= 1 and (j - k) % NTR == 0):
                        rebalance(k, d, names)
            if d in month_ends and d != '1996-12-31':
                values[d] = sum(value(k, d) for k in range(NTR))
        # terminal: sell everything at the 2004-12-31 close, fee on traded value, none on cashed-out names
        d = '2004-12-31'
        total = 0.0
        for k in range(NTR):
            settle_ended(k, d)
            hv = sum(sh * px[t][d] for t, sh in hold[k].items())
            total += cash[k] + hv - C * hv
        values[d] = total
        return [values[m] for m in month_ends], counts

    va, ca = run(lambda m: picks[m])
    vb, cb = run(lambda m: elig_by_month[m])

    ra = np.array([va[i] / va[i - 1] - 1.0 for i in range(1, 97)])
    rb = np.array([vb[i] / vb[i - 1] - 1.0 for i in range(1, 97)])
    act = ra - rb

    # ---------- gates ----------
    n, block = 96, 12
    rng = np.random.default_rng(20261205)
    means = np.empty(10000)
    for i in range(10000):
        starts = rng.integers(0, n - block + 1, size=math.ceil(n / block))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        means[i] = act[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])

    def maxdd(v):
        peak, dd = v[0], 0.0
        for x in v:
            peak = max(peak, x)
            dd = min(dd, x / peak - 1.0)
        return dd
    dda, ddb = maxdd(va), maxdd(vb)
    g1 = bool(act.mean() > 0 and lo > 0)
    g3 = bool(dda >= ddb - 0.10)
    if act.mean() <= 0:
        verdict = 'FAIL'
    elif g1 and g3:
        verdict = 'UNPROVEN_PENDING_GATE2'
    else:
        verdict = 'UNPROVEN'
    summary = dict(policy_id='A-v1.0', engine='claude-engine2', holding_months=96,
                   mean_active_monthly=float(act.mean()), boot_lo=float(lo), boot_hi=float(hi),
                   rule_a_final_value=float(va[-1]), ew_final_value=float(vb[-1]),
                   rule_a_maxdd=float(dda), ew_maxdd=float(ddb),
                   gate1=g1, gate2='not evaluated (2005-2024 active series not in pack)', gate3=g3,
                   verdict_without_gate2=verdict,
                   active_tstat_ahist=float(act.mean() / (act.std(ddof=1) / math.sqrt(n))))

    # ---------- sealed outputs ----------
    prow = [(m, k, t) for m in sorted(picks) for k, t in enumerate(picks[m])]
    pk = pd.DataFrame(prow, columns=['signal_month', 'rank', 'ticker'])
    pk.to_csv(os.path.join(out, 'picks_by_signal.csv'), index=False, lineterminator='\n')
    hm = [m.signal_month for _, m in hold_rows.iterrows()]
    # holding month = month after the signal month
    hmon = [month_ends[i][:7] for i in range(1, 97)]
    mr = pd.DataFrame({'holding_month': hmon, 'month_end': month_ends[1:], 'rule_a_net': ra,
                       'ew_eligible_net': rb, 'active': act})
    mr.to_csv(os.path.join(out, 'monthly_returns.csv'), index=False, lineterminator='\n', float_format='%.12g')
    with open(os.path.join(out, 'summary_gates.json'), 'w') as f:
        json.dump(summary, f, indent=1, sort_keys=True)

    # ---------- structural printout only ----------
    print('signals ranked:', len(picks), 'picks per signal all 20:', all(len(v) == TOP for v in picks.values()))
    print('unranked eligible names:', unranked)
    print('duplicate picks within a signal:', sum(len(v) - len(set(v)) for v in picks.values()))
    print('monthly rows:', len(mr), 'all finite:', bool(np.isfinite(mr[['rule_a_net', 'ew_eligible_net', 'active']].values).all()))
    print('rule A   rebalances/not_bought/cashed_out:', ca)
    print('benchmark rebalances/not_bought/cashed_out:', cb)
    for f in ('picks_by_signal.csv', 'monthly_returns.csv', 'summary_gates.json'):
        print(sha256(os.path.join(out, f)), f)

    # picks identity check against Engine 1's published hash, trying plain serialisations
    target = '9cc9f8903978123cde4ebc9b32e7d184ccaea5612adff9d250e613b1e5eae83f'
    sig_date = dict(zip(sched.signal_month, sched.signal_date))
    hit = None
    for base in (0, 1):
        for mfmt in ('month', 'date'):
            for header in (True, False):
                for le in ('\n', '\r\n'):
                    for cols in (('signal_month', 'rank', 'ticker'), ('signal_month', 'ticker', 'rank')):
                        df = pd.DataFrame({'signal_month': [m if mfmt == 'month' else sig_date[m] for m, _, _ in prow],
                                           'rank': [k + base for _, k, _ in prow],
                                           'ticker': [t for _, _, t in prow]})[list(cols)]
                        b = df.to_csv(index=False, header=header, lineterminator=le).encode()
                        if hashlib.sha256(b).hexdigest() == target:
                            hit = (base, mfmt, header, repr(le), cols)
    print('picks file byte-identical to Engine 1 under a plain serialisation:', hit is not None, hit)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
