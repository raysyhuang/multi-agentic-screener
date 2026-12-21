# EXPLORATORY: can a screen spot "+10% in 7-10 days"? (Claude, 2026-12-20/21)

Research only. Capital 0. Not investment advice. Not a held-out test: these price windows were already used on this branch.
Does not touch prereg-20261205: no monthly rule return, no S&P 500 event before 2005, no Nasdaq-100 event before 2007, no price after 2026-11-12.

## The question (Ray)

How to find a US stock with roughly 10% upside in 7-10 days. Such stocks show up on every gainers list; can they be spotted in advance?

## Short answer

You can find stocks that will move 10%. On large caps, nothing tested here tells you which way, with one weak exception.

1. **Magnitude is easy.** Volatility alone ranks future +10% names (AUC 0.73 Nasdaq-100, 0.77 S&P 500) and ranks future -10% names almost as well (0.70, 0.72).
2. **Base rate.** 6.8% of Nasdaq-100 stock-days (502,398, 2007-2026) and 4.9% of S&P 500 stock-days (2.4M, 2005-2026) closed +10% or better ten sessions later; 5.8% and 4.3% closed -10% or worse.
3. **Gainers lists, momentum, volume, breakouts: no edge** over same-day volatility-matched peers. Daily gainers: 9.6% hit +10% vs 6.7% for the average member, but 9.2% for matched peers. Return lift -0.09% (95% -0.21 to +0.04).
4. **News vs no news (2007-2019): no edge.** Earnings-day pops: lift 0.00%. No-news pops: -0.12%. After an earnings-day pop a further +10% is *less* likely (3.6% vs 5.8%).
5. **Earnings window (next report inside the hold):** +10% and -10% both roughly double. Return lift +0.33% in 2007-2019, -0.18% in 2020-2026. A volatility event, not an edge.
6. **ChatGPT's ADR20 >= 4%:** replicates out of sample as a magnitude signal (touch +10%: 32.4% vs 19.3%), with the downside rising as much (touch -10%: 27.5% vs 16.9%). Return lift +0.31% (-0.14 to +0.78).
7. **ChatGPT's Strategy B (ADR20 >= 4% + earnings window)** vs high-ADR names outside the window: target-first 30.0% vs 27.9% (2007-2019), 34.1% vs 33.4% (2020-2026); bracket P&L +0.08% vs +0.06%, and +0.62% vs +1.05%. No edge from the window.
8. **The one exception: panic washouts.** 5-day drop of 2.5 sigma while VIX >= 25: +0.93% over matched peers in ten sessions (95% +0.41 to +1.66, t 2.9), +10% hit 17.5% vs 12.3%. Same drop with VIX < 25: -0.39%. One hit among 11 tests, absent in 2020. Weak evidence.
9. **Exits do not create edge.** +10%/-5% bracket: target first 11.6%, stop first 34.4%, +0.32% per trade vs +0.51% for holding.

## Not tested

Small and mid caps (where the literature puts most short-horizon effects), analyst revisions, options signals, guidance text. See HANDOFF_DATA_TASKS.md.

## Limits

Large caps only. 40 Nasdaq-100 tickers have no FMP earnings rows (mostly delisted), about 11% of 2007-2019 stock-days. Returns are price only, gross of costs.
Second independent implementation matched on all 502,398 stock-days. Placebo (5 random names a day): -0.05%.
Data notes: seven misprinted Massive bars on 2007-06-13 (BBBY, IDXX, NTES, SGEN, SIAL, SIRI, XLNX) were removed; the S&P daily closes contain many bad prints and were used for base rates only.

## Files

- SPEC.md (sha256 in SPEC.sha256, frozen before outcomes), AMENDMENTS.md (A1-A3 before outcomes; B1 ADR test and B2 earnings tests, each written before its outcomes)
- code/: build_ndx, analysis_u1 (Nasdaq-100), analysis_u2 (S&P 500 base rates), verify (second engine, placebo, post-hoc washout grid), adr_test, earn_test
- results/: JSON outputs of each script
- HANDOFF_DATA_TASKS.md: data needed for the small-cap rerun
- DRAFT_PREREG_MAS_PANIC_v1.0.md, v1.1.md, v1.2.md, v1.3.md: draft paper sleeve for finding 8. v1.3 is the final draft put to Ray for approval; earlier versions are kept unchanged. **Not approved, not binding.**
- precision/: simulation on SYNTHETIC outcomes of what the forward test can detect, the comparison of interval methods, and the interval-safeguard scan. No returns used. Start at precision/README.md
- MEMBERSHIP_SOURCE_CHECK_20261221.md: what Nasdaq publishes about index membership without a login, and what its terms say about recording it
- trackb/: feasibility of an independent historical replication on untouched data (US before 2007, Japan, Europe). No outcome opened. Start at trackb/README.md

Inputs: queen/ndx100-fill-20261114-v1.1/raw/adj, queen/spmo-topk-20261113/data/derived_daily_closes_*_px.csv.gz, codex/earnings-ndx-20261221/earnings.csv @7d8d95c, jmccarrell/n100tickers @16eaf93, Cboe VIX via github.com/datasets/finance-vix.
