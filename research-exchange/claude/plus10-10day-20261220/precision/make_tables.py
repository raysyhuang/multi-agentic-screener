"""Prints the markdown tables used in precision/README.md from the result files, so no number is typed by hand."""
import sys, json, pandas as pd, numpy as np
MAIN, SUP, STRUCT, FEAS = sys.argv[1:5]; INV = sys.argv[5] if len(sys.argv) > 5 else None
M = json.load(open(MAIN)); D = pd.DataFrame(M['rows']); S = json.load(open(SUP)); ST = json.load(open(STRUCT)); F = pd.DataFrame(json.load(open(FEAS)))
p = lambda x, k=1: ('%%.%df' % k) % (100 * float(x))
H = D[D.pattern == 'historical']
print('### T1 calibration\n'); print('| Scenario | Share of variance common to an episode | to a signal date | Per-entry SD | Episode-effect SD | Date-effect SD | Implied SE of the exploratory estimate |'); print('|---|---|---|---|---|---|---|')
for k, c in M['calibration'].items(): print('| %s | %s%% | %s%% | %s%% | %s%% | %s%% | %s%% |' % (k, p(c['rhoE'], 0), p(c['rhoD'], 0), p(c['sd_entry']), p(c['sd_episode_effect'], 2), p(c['sd_date_effect'], 2), p(c['implied_true_se_exploratory'], 2)))
print('\n### T2 coverage and false PASS by method\n'); names = [('cr1', 'Cluster-robust t (CR1)'), ('cv3', 'Cluster jackknife (CV3)'), ('pct', 'Whole-episode percentile bootstrap (v1.1 primary)'), ('wcr', 'Restricted wild cluster bootstrap'), ('ep_t', 't on episode means (different estimand)')]
print('| Method | Coverage, historical episode sizes (36 cells) | Lowest coverage, any pattern (108 cells) | False PASS, historical | Highest false PASS, any pattern |'); print('|---|---|---|---|---|')
for k, nm in names: print('| %s | %s to %s%% | %s%% | %s to %s%% | %s%% |' % (nm, p(H['cover_' + k].min()), p(H['cover_' + k].max()), p(D['cover_' + k].min()), p(H['pass_%s_0' % k].min()), p(H['pass_%s_0' % k].max()), p(D['pass_%s_0' % k].max())))
print('| v1.1 rule: percentile bootstrap AND the t check | n/a | n/a | %s to %s%% | %s%% |' % (p(H['pass_v11_0'].min()), p(H['pass_v11_0'].max()), p(D['pass_v11_0'].max())))
print('\n### T3 v1.1 rule against the wild bootstrap, P(PASS) at a true edge of +1%, historical sizes\n'); print('| Episodes | Entries | Base: v1.1 rule | Base: wild bootstrap | High dependence: v1.1 rule | High dependence: wild bootstrap |'); print('|---|---|---|---|---|---|')
for (G, N), g in H.groupby(['G', 'N']):
    lo = g[g.dep == 'low'].iloc[0]; hi = g[g.dep == 'high'].iloc[0]; print('| %d | %d | %s%% | %s%% | %s%% | %s%% |' % (G, N, p(lo['pass_v11_0.01']), p(lo['pass_wcr_0.01']), p(hi['pass_v11_0.01']), p(hi['pass_wcr_0.01'])))
print('\n### T4 one formal read, wild bootstrap, historical episode sizes\n'); R = pd.DataFrame(S['rows']); I = pd.DataFrame(S['inversion'])
print('| Episodes | Entries | Scenario | False PASS | Coverage | Jackknife half-width | +0.5% | +1.0% | +1.5% | +2.0% | +3.0% |'); print('|---|---|---|---|---|---|---|---|---|---|---|')
for _, r in R.iterrows(): print('| %d | %d | %s | %s%% | %s%% | %s%% | %s%% | %s%% | %s%% | %s%% | %s%% |' % (r.G, r.N, r.scenario, p(r.false_pass), p(r.coverage), p(r.hw_cv3, 2), p(r['pass_0.005']), p(r['pass_0.01']), p(r['pass_0.015']), p(r['pass_0.02']), p(r['pass_0.03'])))
print('\n### T5 half-width of the reported (inverted) interval\n'); print('| Episodes | Entries | Scenario | Inverted interval, mean half-width | median | Jackknife, mean | Coverage of the inverted interval |'); print('|---|---|---|---|---|---|---|')
for _, r in I.iterrows(): print('| %d | %d | %s | %s%% | %s%% | %s%% | %s%% |' % (r.G, r.N, r.scenario, p(r.hw_inversion_mean, 2), p(r.hw_inversion_median, 2), p(r.hw_cv3_mean, 2), p(r.coverage)))
print('\n### T6 skewed noise, true edge 0 (nominal 2.5% per side)\n'); print('| Episodes | Entries | Noise | Wild bootstrap false PASS / false FAIL | Jackknife | t on episode means |'); print('|---|---|---|---|---|---|')
for r in S['skew']: print('| %d | %d | %s | %s%% / %s%% | %s%% / %s%% | %s%% / %s%% |' % (r['G'], r['N'], r['noise'], p(r['wcr_pass']), p(r['wcr_fail']), p(r['cv3_pass']), p(r['cv3_fail']), p(r['ep_pass']), p(r['ep_fail'])))
print('\n### T7 one read against two looks\n'); T = pd.DataFrame(S['two_look']); SP = pd.DataFrame(S['splits'])
print('| Scenario | Plan | True edge 0: PASS | +1.0%: at 10 episodes / by 20 | +1.5% | +2.0% |'); print('|---|---|---|---|---|---|')
for name in T.scenario.unique():
    g = T[T.scenario == name].set_index('mu')
    print('| %s | One read at 10 episodes, 5%% | %s%% | %s%% / n/a | %s%% / n/a | %s%% / n/a |' % (name, p(g.one_read_10[0.0]), p(g.one_read_10[0.01]), p(g.one_read_10[0.015]), p(g.one_read_10[0.02])))
    print('| %s | One read at 20 episodes, 5%% | %s%% | n/a / %s%% | n/a / %s%% | n/a / %s%% |' % (name, p(g.one_read_20[0.0]), p(g.one_read_20[0.01]), p(g.one_read_20[0.015]), p(g.one_read_20[0.02])))
    for a1, a2 in ((0.04, 0.01), (0.025, 0.025), (0.01, 0.04)):
        h = SP[(SP.scenario == name) & (SP.a1 == a1) & (SP.a2 == a2)].set_index('mu')
        print('| %s | Two looks, %s%% then %s%% | %s%% | %s%% / %s%% | %s%% / %s%% | %s%% / %s%% |' % (name, p(a1, 1), p(a2, 1), p(h.total_pass[0.0]), p(h.early_pass[0.01]), p(h.total_pass[0.01]), p(h.early_pass[0.015]), p(h.total_pass[0.015]), p(h.early_pass[0.02]), p(h.total_pass[0.02])))
print('\n### T8 years to reach the floors from a 1 January start (structure only)\n'); a = F[F.floors.apply(lambda x: x[0] == 300)].set_index('start'); b = F[F.floors.apply(lambda x: x[0] == 600)].set_index('start')
print('| Start | 300 / 50 / 10: years | entries | dates | 600 / 100 / 20: years | entries | dates |'); print('|---|---|---|---|---|---|---|')
for y in a.index: print('| %d | %s | %d | %d | %s | %d | %d |' % (y, '%.1f' % a.years[y], a.entries[y], a.dates[y], ('%.1f' % b.years[y]) if pd.notna(b.years[y]) else 'not reached by 2026-11-12', b.entries[y], b.dates[y]))
E = pd.DataFrame(ST['episodes']); q = E[E.qualifying]; Rw = pd.DataFrame(ST['signals']); hm = Rw[Rw.H & Rw.matched]
print('\n### T9 structure\n'); print('sessions %d | stressed %d | episodes %d | qualifying %d | qualifying and completed %d | episodes of 3 stressed sessions or fewer %d, of which qualifying %d' % (ST['sessions'], ST['stressed_sessions'], len(E), len(q), int((E.qualifying & E.completed).sum()), int((E.stressed <= 3).sum()), int(((E.stressed <= 3) & E.qualifying).sum())))
print('S signals %d on %d dates | H entries %d | matched H %d on %d dates | unmatched %d' % (len(Rw), Rw.date.nunique(), int(Rw.H.sum()), len(hm), hm.date.nunique(), int((Rw.H & ~Rw.matched).sum())))
print('matched H per qualifying episode: min %d, quartiles %.0f / %.1f / %.0f, max %d, mean %.0f | episodes under 10 entries %d | largest share %s%% | top three %s%%' % (q.H_matched.min(), q.H_matched.quantile(.25), q.H_matched.median(), q.H_matched.quantile(.75), q.H_matched.max(), q.H_matched.mean(), int((q.H_matched < 10).sum()), p(q.H_matched.max() / q.H_matched.sum(), 0), p(q.H_matched.nlargest(3).sum() / q.H_matched.sum(), 0)))
print('ex-ante 10-session sigma of matched H entries: median %s%%, quartiles %s%% / %s%%' % (p(hm.s10.median()), p(hm.s10.quantile(.25)), p(hm.s10.quantile(.75))))
print('entries per matched signal date: %.2f | matched H entries with 5 controls: %s%%' % (len(hm) / hm.date.nunique(), p((hm.n_controls == 5).mean(), 0)))
print('published-table episode-effect SD: %s%%' % p(S['episode_sd_from_published_table'], 2))
if INV:
    D10 = pd.DataFrame(json.load(open(INV))['rows']); label = {'historical': 'historical sizes', 'concentrated': 'one episode holds 60%', 'extreme': 'one episode holds 80%, three hold one entry each'}
    print('\n### T10 interval safeguards: scan of 801 values per cohort\n'); print('| Episodes | Entries | Shape | Cohorts | No rejection 40 standard errors out | Accepted values not one unbroken run | Verdict changed by reading it from the interval |'); print('|---|---|---|---|---|---|---|')
    for (G, N, pat), g in D10.groupby(['G', 'N', 'pattern'], sort=False):
        n = 3000 * len(g); print('| %d | %d | %s | %s | %d (%s%%) | %d (%s%%) | %d (%s%%) |' % (G, N, label[pat], format(n, ','), g.not_bracketed.sum(), p(g.not_bracketed.sum() / n, 2), g.disconnected.sum(), p(g.disconnected.sum() / n, 2), g.verdict_differs.sum(), p(g.verdict_differs.sum() / n, 2)))
