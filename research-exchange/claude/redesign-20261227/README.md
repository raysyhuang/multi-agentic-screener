# Redesign study (Claude, 2026-12-27). EXPLORATORY, capital 0, not investment advice

Written up in `docs/REDESIGN_2026-12-27.md` on branch `redesign/core-20261227`. SPEC.md was written before E1-E4, AMENDMENTS.md before E5.
Uses the already-used Nasdaq-100 window; prereg-20261205 held-out data was not touched.

| Test | Result |
|---|---|
| E1 washout, next-open fills | +0.72% vs matched peers [+0.15, +1.42]; +0.11% vs QQQ [-0.49, +0.94]; n=1,275, 33 episodes |
| E2 what is predictable | next-10-session return: rank IC 0.014-0.018; volatility: 0.63-0.64 |
| E3 index rules | vol-sized QQQ beats holding on Sharpe in both halves; 200-day trend fails 2007-2016 |
| E4 washout as a portfolio | 3.7% a year; adds nothing to the core's Sharpe |
| E5 untouched histories | vol-sized: smaller drawdown 6/6, higher Sharpe 3/6. Pass rule (both) met in 3/6 |

NOTE for MAS-Panic v1.3 (still unapproved): E1 opened next-open outcomes on already-used data. No v1.3 rule was changed.
E1 follows its signal, entry, exit, cost and control rules, with a 20-session date block instead of episodes for the calm row,
a last-valid-close exit for missing bars, and a percentile episode bootstrap rather than v1.3's wild bootstrap.

Run: `code/e1_e4.py PANEL VIX ADJ DIV OUT`, `code/e2.py PANEL VIX OUT`, `code/e5.py ADJ DIV EU OUT`. PANEL comes from
`../plus10-10day-20261220/code/build_ndx.py`; US 1999-2006 data from the `arch` package; EU is R `EuStockMarkets`.
