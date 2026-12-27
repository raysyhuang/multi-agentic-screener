# Independent Codex MAS follow-up — 2026-12-27

## Decision

No new stock-picking pipeline earns promotion. Keep PR #137's core as a **paper allocation/risk-control experiment**, not a claim that it predicts stock direction. Keep washout as paper observation only. Do not allocate real capital based on this study; no production job or execution code added.

Three exploratory diagnostics on real, cached Polygon/FMP data, distinct from the original Claude redesign. The specs were written locally before each respective model run, not externally preregistered; the expected-payoff study followed observation of the classifier results. These samples have been used for other MAS research; no claim of untouched holdout or formal statistical confirmation.

## 1. Is a 10% stock gain forecastable after earnings?

Price source: 3,219,830 daily bars, 4,722 symbols, 2023-07-10 to 2026-09-18, from MAS's Polygon wide cache. Existing FMP cached earnings records: 53,126 report rows in window, 33,208 accepted after requiring known outcomes and prior liquidity. 19,358 in chronological test years 2025 and 2026; 13,809 / 24,746 available training events with exit before test start. Data hashes and counts are in results.json; no raw licensed data committed.

Fixed training 90th percentile threshold, logistic probability of **terminal** +10% in ten sessions. Report date has unknown release time; use first session strictly after report date close; enter following open and exit tenth session close. Cost 20 bp round trip.

| 2025–2026 pooled | n | +10% frequency | Mean net | vs same-window SPY (same costs) | Monthly-block 95% interval | AUC |
|---|---:|---:|---:|---:|---:|---:|
| All eligible event trades |19,358|9.69%|−0.08%|−0.26%|[−0.80%, +0.35%]|—|
| Price-only classifier |1,963|19.15%|−0.69%|−0.43%|[−1.78%, +1.04%]|0.637|
| Earnings-only classifier |1,596|9.65%|−0.12%|−0.34%|[−1.25%, +0.59%]|0.521|
| Combined classifier |1,920|19.01%|−0.73%|−0.44%|[−1.77%, +1.07%]|0.637|
| EPS ≥10%, revenue ≥2% |4,094|11.02%|+0.02%|+0.00%|[−0.66%, +0.69%]|—|

Combined classifier Brier 0.08632 vs price only 0.08633, essentially the same; earnings only 0.08753. Selecting likely large gainers is not selecting profitable trades: the higher upside frequency comes with downside risk. Combined net −1.71% in 2025, +0.69% in 2026. Price model −1.56%, +0.51%. Cost stress (50bp) makes them worse. All results including concentration and yearly metrics are in results.json.

## 2. Predict payoff directly

Ridge regression on stock minus SPY expected ten-session return, fixed feature sets and training threshold; no reuse of test labels in fit. Separate exploratory follow-up.

| Model | Test selections | Pooled net | vs SPY | 95% interval | 2025 net | 2026 net |
|---|---:|---:|---:|---:|---:|---:|
| price only |1,570|−0.14%|−0.13%|[−0.93%, +0.61%]|−0.79%|+0.82%|
| price + earnings |1,464|−0.06%|+0.04%|[−0.96%, +0.92%]|−0.77%|+1.13%|

Pooled Spearman excess correlations 0.004 and 0.006, respectively. Not predictive enough. Reject promotion, not proof that all earnings-related information is useless. We did **not** test transcripts, guidance, contemporaneous estimate revisions, or true point-in-time earnings vintages.

## 3. Allocation alternatives (price-only comparison)

2,652 real Polygon grouped-market sessions (2016-03-18 to 2026-10-05); 2016 warmup, 2,452 evaluated sessions 2017-01-03 to 2026-10-05. All ETFs split-adjusted, dividends/interest excluded; cash 0%. Same cost 5bp traded notional, next open execution. Thus not directly comparable to the dividend-inclusive 2007–2026 results in PR #137. Original QQQ core independently reimplemented, same 15%/20 sessions/10-point band; not an exact replay of production code.

| Strategy | CAGR | Sharpe (rf=0) | Max DD | CAGR 2017–21 | CAGR 2022–26 |
|---|---:|---:|---:|---:|---:|
| Buy/hold QQQ |20.89%|0.95|−35.62%|27.25%|14.53%|
| 15% volatility-target QQQ |16.86%|1.12|−21.71%|19.60%|14.04%|
| Equal QQQ/GLD/IEF monthly |11.27%|1.08|−22.06%|13.00%|9.47%|
| Monthly 200d trend-filter QQQ/GLD/IEF |9.18%|1.10|−12.07%|9.33%|9.02%|

At 20bp/notional, core CAGR 16.48%, Sharpe 1.10; trend 8.85%, Sharpe 1.07. Trend diversification trades away return for lower historical drawdown; it is not a replacement for a stock-picking signal. Keep core paper-only. Do not select one on these same-data results.

## Limits and next test

- Report cache actual/estimates may be revised; not contemporaneous vintages. No historical earnings release timestamps or transcripts. Universe cache not point-in-time eligible membership, adjusted price screen can be affected by later split, 59 events lacking entry/exit are excluded. Monthly resampling handles overlapping observations approximately; no formal selection-adjusted inference. Event statistics are overlapping trade observations, **not a portfolio backtest or CAGR**.
- ETF result excludes distribution returns, including material bond interest and dividends, potentially underestimating alternatives; all hold/cash comparisons price-only. ETF asset/window choices are exploratory, hindsight exposure to 2017–26; no conclusion about future returns.
- Next gate: actual point-in-time event information, e.g. first-release guidance versus contemporaneous consensus, timestamped upgrades/downgrades, and transcript-based surprise about operating outlook. Freeze data vintages, then define out-of-time test before fitting; only if net excess is positive across market regimes and robust to costs, concentration, and delistings, build a capital-constrained paper strategy. No transcript-data backtest claimed.
- PR #137 remains a draft with workflow migration and VPS shutoff outstanding. This research does not alter schedules, broker, or database.

## Replay

From an environment containing pandas, numpy, scikit-learn, pyarrow:
```sh
python backtest.py --mas-root /path/to/MAS --output results.json
python direction.py --mas-root /path/to/MAS --output direction_results.json
python etf_backtest.py --grouped /path/to/MAS/outputs/pit_universe/2026-10-06/raw/grouped --output etf_results.json
```
Input exact hashes in summary files; no source price or earnings data included. Fixed date splits and costs in specs. Python scripts ran successfully against the actual local cache; result files were generated by the scripts.
