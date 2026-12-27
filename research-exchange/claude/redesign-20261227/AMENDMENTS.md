# Amendments (each written before its own outcomes)

E5 (2026-12-27, after E1-E4 were read, before any E5 number). E3's vol-sized core was the best of three index rules,
so it is checked on data this project has never used: Nasdaq Composite and S&P 500 daily, 1999-01..2006-12 (from the `arch`
Python package), and DAX, SMI, CAC, FTSE daily 1991-1998 (R `EuStockMarkets`). Rule unchanged: min(1, 15%/20-day vol), 0.10 band, 5 bp.
Price only. Signal at close t. US series trade the next open where an open exists; European series have closes only, so they
trade the NEXT close (one day later, conservative). 200-day trend reported beside it, same treatment.
Pass = higher Sharpe than buy-and-hold AND smaller max drawdown. Reported per series, no pooling.
E5b sensitivity (descriptive, cannot change the chosen setting): vol target 10/12/15/20/25%, lookback 10/20/40/60, on QQQ 2007-2026.
E5c: paired 20-session block bootstrap of the Sharpe difference, vol-sized minus hold, QQQ 2007-2026; and the comparison with
a CONSTANT exposure equal to the rule's own average exposure, which is the fair test of whether the timing adds anything.
