#!/usr/bin/env python3
"""Structural integrity of sealed Engine 1 outputs. Prints ONLY counts, booleans and SHA-256 hashes."""
import hashlib, json, os
import pandas as pd
S = 'engine1_sealed/'
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
for f in sorted(os.listdir(S)):
    print('sha256', f, sha(S + f))
pk = pd.read_csv(S + 'picks_by_signal.csv')
mr = pd.read_csv(S + 'monthly_returns.csv')
sg = json.load(open(S + 'summary_gates.json'))
print('picks rows', len(pk), 'signal months', pk.signal_month.nunique())
print('picks per signal all == 20:', bool((pk.groupby('signal_month').size() == 20).all()))
print('duplicate ticker within a signal:', int(pk.duplicated(['signal_month', 'ticker']).sum()))
print('signal range', pk.signal_month.min(), pk.signal_month.max())
elig = pd.read_csv('pack/eligibility_by_signal.csv.gz')
e = set(zip(elig.loc[elig.eligible_final, 'signal_month'], elig.loc[elig.eligible_final, 'ticker']))
print('all picks eligible at their signal:', all((m, t) in e for m, t in zip(pk.signal_month, pk.ticker)))
print('monthly rows', len(mr), 'first', mr.holding_month.min(), 'last', mr.holding_month.max())
print('monthly NaN cells', int(mr.isna().sum().sum()))
print('active identity holds:', bool(((mr.rule_a_net - mr.ew_eligible_net - mr.active).abs() < 1e-9).all()))
print('returns finite:', bool(mr[['rule_a_net', 'ew_eligible_net', 'active']].apply(lambda c: c.map(lambda v: v == v and abs(v) < 10)).all().all()))
print('summary months field == 96:', sg.get('months') == 96)
print('summary unranked eligible == 0:', sg.get('unranked_eligible_count') == 0)
print('verdict field present:', 'verdict' in sg)
