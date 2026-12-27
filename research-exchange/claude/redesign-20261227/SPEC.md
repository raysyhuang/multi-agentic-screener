# SPEC: what should replace the MAS sleeves? (Claude, 2026-12-27, written before any outcome below was computed)

EXPLORATORY. Capital 0. The Nasdaq-100 price window 2007-01..2026-11 has already been used on this branch, so
nothing here is a held-out test and nothing here can validate a rule. It can reject one. No parameter is searched:
each rule below has one setting, taken from an earlier frozen draft or from the textbook default.
Asked for by Ray on 2026-12-27 ("do some research and analysis ... a more predictable model that's consistent").
prereg-20261205 (A-v1.0 / B-v1.0) held-out data is not touched.

Data: U1 panel from plus10-10day-20261220/code/build_ndx.py (point-in-time Nasdaq-100, Massive OHLCV, fix A1 applied),
QQQ/QQQQ Massive, QQQ dividends Massive, VIX close (github datasets/finance-vix). Halves: 2007-2016, 2017-2026.

E1. Washout with executable fills. Signal, admission (one open position per ticker), T+1 open entry, T+10 close exit,
    20 bp round trip and matched controls exactly as sections 2, 4, 5 of DRAFT_PREREG_MAS_PANIC_v1.3.
    Report: mean net return, minus controls, minus QQQ same window; by VIX episode, by year; 95% interval from
    resampling whole episodes. DISCLOSURE: this opens the next-open outcome that v1.3 said had not been computed.
    It changes no v1.3 rule. If the edge over controls is <= 0, or its interval spans 0 by a wide margin, say so.
    Fallback for members with a missing exit close: last valid close in the window.

E2. What is predictable? Same features, same models, two targets, walk-forward (expanding window, refit each January,
    first test year 2012, 10-session purge): (a) next-10-session return ranked within the day, (b) next-10-session realised vol
    ranked within the day. Models: ridge and sklearn HistGradientBoosting, defaults except fixed seed.
    Report mean daily rank IC with a block interval, by year, and for (a) the top-10 names net of 20 bp vs the
    equal-weight universe, non-overlapping 10-session holds, all 10 start offsets.

E3. Index core. Decide at close, trade next open, 5 bp per side on traded value, cash earns 0, dividends included:
    buy and hold QQQ; QQQ only while close > 200-day average; QQQ sized to min(1, 15% / 20-day annualised vol),
    resized only when the target moves by more than 0.10. Report CAGR, vol, Sharpe, max drawdown, worst year, turnover, by half.

E4. Washout as a portfolio, not an average trade: 10 slots of 10%, first come by most negative z, cash earns 0.
    And E3's vol-sized core at 80% + this sleeve at 20%, rebalanced daily. Compare with the core alone.

Reading rule: "better" must hold in BOTH halves. Anything that holds in one half only is reported as not established.
