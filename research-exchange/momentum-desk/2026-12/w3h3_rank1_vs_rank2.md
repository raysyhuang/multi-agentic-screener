# Quarterly S&P 500 momentum (W3H3): rank #1 vs rank #2

**DIAGNOSTIC — paper research only. No orders.** Generated 2026-12-29 (Asia/Shanghai). All data were already saved locally; **0 external API calls**. Frozen directories were read only.

The sharp advantage of rank #1 in Chart 1 does not appear in the 2015–2025 ten-year test: quarterly rank #1 earned a median 3.8% a year and lost to SPY in every starting phase. Over the recent eight quarters, the strict point-in-time test also earns far less than the chart. Removing only the 365-day seasoning rule recovers much of the SNDK gain, but not the whole chart result.

## Part 1 — 2015–2025, frozen v18 engine

Each phase starts on the first trading day of its starting month in 2015 and liquidates on the first trading day of the same month in 2025. Signals use the previous month-end close; trades occur at the close of the next month’s first trading day. Rank by the prior 3-month price return among point-in-time S&P 500 members continuously in the index for at least 365 days. Costs are 25bp per side on traded value, including initial entry and final liquidation. Top 2 is the frozen **W3H3K2** cell, reset to equal weight at each rebalance. SPY is gross buy-and-hold over the identical dates.

**UNKNOWN:** rank #2 and Top 2 fail in phases **1, 4, 7 and 10**, which are exactly the calendar-quarter phases. At 2018-12-31, SCG ranked #2 (+22.9%); Dominion’s acquisition became effective 2019-01-02, so SCG could not be bought at execution. The strict engine records UNKNOWN and does not substitute another stock.

### Strict results (known phases only)

| Strategy | Known phases | Median CAGR | Mean CAGR | CAGR min–max | Median daily max DD | Worst daily max DD | Beat SPY price | Beat SPY total return |
|---|---|---|---|---|---|---|---|---|
| Rank #1 only | 12/12 | 3.8% | 4.0% | 1.7% to 7.4% | -72.7% | -75.6% | 0/12 | 0/12 |
| Rank #2 only | 8/12 | 15.0% | 15.0% | 8.8% to 20.3% | -70.2% | -71.7% | 6/8 | 5/8 |
| Top 2 equal-weight | 8/12 | 13.0% | 12.8% | 8.2% to 15.9% | -62.0% | -66.0% | 5/8 | 5/8 |
| SPY price | 12/12 | 11.5% | 11.6% | 10.2% to 13.3% | -34.1% | -34.1% | — | — |
| SPY total return | 12/12 | 13.4% | 13.5% | 12.2% to 15.2% | -33.7% | -33.7% | — | — |

The strict rank #2 and Top 2 summaries exclude all four calendar-quarter phases, so they are not directly comparable with rank #1 across all 12 phases.

### Common eight phases known for every strategy

| Strategy | Known phases | Median CAGR | Mean CAGR | CAGR min–max | Median daily max DD | Worst daily max DD | Beat SPY price | Beat SPY total return |
|---|---|---|---|---|---|---|---|---|
| Rank #1 only | 8/8 | 4.4% | 4.6% | 2.5% to 7.4% | -74.2% | -75.6% | 0/8 | 0/8 |
| Rank #2 only | 8/8 | 15.0% | 15.0% | 8.8% to 20.3% | -70.2% | -71.7% | 6/8 | 5/8 |
| Top 2 equal-weight | 8/8 | 13.0% | 12.8% | 8.2% to 15.9% | -62.0% | -66.0% | 5/8 | 5/8 |
| SPY price | 8/8 | 11.5% | 11.6% | 10.2% to 12.8% | -34.1% | -34.1% | — | — |
| SPY total return | 8/8 | 13.4% | 13.5% | 12.2% to 14.7% | -33.7% | -33.7% | — | — |

### Separate S1-style sensitivity, including the calendar-quarter phases

Following the saved S1 convention for an unavailable price, the untradable SCG slot stays in cash from 2019-01-02 to 2019-04-01. For Top 2, the other half still buys rank #1 (RHT); no replacement stock is bought. This is a sensitivity only; the strict calendar-quarter results remain UNKNOWN.

| Strategy | Known phases | Median CAGR | Mean CAGR | CAGR min–max | Median daily max DD | Worst daily max DD | Beat SPY price | Beat SPY total return |
|---|---|---|---|---|---|---|---|---|
| Rank #1 only | 12/12 | 3.8% | 4.0% | 1.7% to 7.4% | -72.7% | -75.6% | 0/12 | 0/12 |
| Rank #2 only | 12/12 | 12.1% | 12.0% | 3.4% to 20.3% | -69.1% | -71.7% | 6/12 | 5/12 |
| Top 2 equal-weight | 12/12 | 11.2% | 10.9% | 5.5% to 15.9% | -57.9% | -66.0% | 5/12 | 5/12 |
| SPY price | 12/12 | 11.5% | 11.6% | 10.2% to 13.3% | -34.1% | -34.1% | — | — |
| SPY total return | 12/12 | 13.4% | 13.5% | 12.2% to 15.2% | -33.7% | -33.7% | — | — |

### Calendar-quarter phase matching Chart 1 (phase 1: 2015-01-02 → 2025-01-02)

| Strategy | CAGR | Daily max DD | 1万 becomes | Positive quarters (net) | Quarters beating SPY price (net) |
|---|---|---|---|---|---|
| Rank #1 only | 4.4% | -49.1% | 1.54万 | 25/40 | 19/40 |
| Rank #2 only | UNKNOWN | UNKNOWN | UNKNOWN | — | — |
| Rank #2 only — S1-style sensitivity | 7.4% | -68.0% | 2.04万 | 23/40 | 18/40 |
| Top 2 equal-weight | UNKNOWN | UNKNOWN | UNKNOWN | — | — |
| Top 2 equal-weight — S1-style sensitivity | 8.9% | -52.3% | 2.35万 | 24/40 | 18/40 |
| SPY price | 11.0% | -34.1% | 2.85万 | — | — |
| SPY total return | 13.0% | -33.7% | 3.39万 | — | — |

### All 12 phases — CAGR / daily max drawdown

| Phase | Window | #1 | #2 | Top 2 | SPY price | SPY total return |
|---|---|---|---|---|---|---|
| 1 | 2015-01-02 → 2025-01-02 | 4.4% / -49.1% | UNKNOWN (S1-style 7.4% / -68.0%) | UNKNOWN (S1-style 8.9% / -52.3%) | 11.0% | 13.0% |
| 2 | 2015-02-02 → 2025-02-03 | 5.5% / -75.6% | 10.0% / -71.7% | 10.2% / -66.0% | 11.5% | 13.4% |
| 3 | 2015-03-02 → 2025-03-03 | 4.8% / -72.7% | 14.5% / -70.2% | 13.0% / -57.9% | 10.7% | 12.6% |
| 4 | 2015-04-01 → 2025-04-01 | 1.7% / -55.7% | UNKNOWN (S1-style 3.4% / -68.0%) | UNKNOWN (S1-style 5.5% / -52.3%) | 10.6% | 12.5% |
| 5 | 2015-05-01 → 2025-05-01 | 2.6% / -75.6% | 8.8% / -71.5% | 8.2% / -66.0% | 10.2% | 12.2% |
| 6 | 2015-06-01 → 2025-06-02 | 4.0% / -72.7% | 15.5% / -70.2% | 13.1% / -57.9% | 10.8% | 12.8% |
| 7 | 2015-07-01 → 2025-07-01 | 1.9% / -61.0% | UNKNOWN (S1-style 4.9% / -68.0%) | UNKNOWN (S1-style 6.3% / -52.3%) | 11.5% | 13.4% |
| 8 | 2015-08-03 → 2025-08-01 | 7.4% / -75.6% | 16.8% / -60.0% | 14.4% / -66.0% | 11.5% | 13.4% |
| 9 | 2015-09-01 → 2025-09-02 | 3.7% / -72.7% | 14.2% / -70.2% | 12.2% / -57.9% | 12.8% | 14.7% |
| 10 | 2015-10-01 → 2025-10-01 | 2.4% / -61.0% | UNKNOWN (S1-style 8.0% / -68.0%) | UNKNOWN (S1-style 8.4% / -52.3%) | 13.3% | 15.2% |
| 11 | 2015-11-02 → 2025-11-03 | 6.7% / -75.6% | 20.0% / -60.0% | 15.9% / -66.0% | 12.5% | 14.4% |
| 12 | 2015-12-01 → 2025-12-01 | 2.5% / -72.7% | 20.3% / -70.2% | 15.3% / -57.9% | 12.4% | 14.3% |

### Distinct 3-month legs

Each entry–exit window is counted once, using the earliest phase that contains it, as in the previous W10H2 analysis. Net leg return runs from equity just after entry to equity just after the exit rebalance or final liquidation; it includes actual switching costs. A few overlapping windows differ only because one phase reached its final liquidation.

| Set | Strategy | Distinct windows | Median net | Mean net | Positive (net) | Beat SPY price (net) | Beat SPY total return (net) |
|---|---|---|---|---|---|---|---|
| Strict | Rank #1 only | 129 | 1.58% | 2.63% | 55.8% | 45.0% | 42.6% |
| Strict | Rank #2 only | 86 | 3.36% | 6.65% | 59.3% | 51.2% | 51.2% |
| Strict | Top 2 equal-weight | 86 | 0.79% | 4.46% | 59.3% | 47.7% | 47.7% |
| Including S1-style | Rank #2 only | 129 | 2.38% | 6.00% | 58.9% | 49.6% | 49.6% |
| Including S1-style | Top 2 equal-weight | 129 | 1.81% | 4.31% | 59.7% | 46.5% | 46.5% |
| Same 129 windows | SPY price | 129 | 3.88% (gross) | 3.04% (gross) | — | — | — |
| Same 129 windows | SPY total return | 129 | 4.36% (gross) | 3.47% (gross) | — | — | — |

Across the same 129 windows including the S1-style sensitivity, rank #1 beat rank #2 in 59 and rank #2 beat rank #1 in 70.

With three-month holding periods, the 12 starting phases contain only three distinct underlying rebalance schedules, shifted at the endpoints. The phases therefore substantially overlap.

Verification: rank #1 and Top 2 reproduce every frozen v18 path exactly (wealth and daily drawdown). All recorded holdings match the frozen v18 rankings, and compounding the leg returns reproduces each path’s final wealth.

## Part 2 — 2025 Q1 through 2026 Q4 (partial), ending 2026-12-23 US close

Seasoned = actual S&P 500 member on the signal day and continuously a member for the preceding 365 days. Unseasoned = actual member on the signal day, with no minimum membership period. Ticker renames preserve membership continuity. Two execution conventions are shown: the standard 432-grid close on the first trading day of the new quarter, and the quarter-end close. Net results charge 25bp per side, including entry and final exit; a stock selected again is not sold and rebought.

### Standard 432-grid execution: 2025-01-02 → 2026-12-23

| Universe | Strategy | Gross return | Gross value | Net 25bp return | Net value | Positive quarters gross | Positive quarters net | Net quarters beating SPY price | Max drawdown (net) |
|---|---|---|---|---|---|---|---|---|---|
| PIT seasoned ≥365 days | #1 | +51.9% | 1万 → 1.52万 | +45.9% | 1万 → 1.46万 | 6/8 | 6/8 | 5/8 | -55.7% |
| PIT seasoned ≥365 days | #2 | +65.9% | 1万 → 1.66万 | +59.4% | 1万 → 1.59万 | 5/8 | 5/8 | 5/8 | -66.2% |
| PIT seasoned ≥365 days | Top 2 equal-weight | +63.1% | 1万 → 1.63万 | +56.7% | 1万 → 1.57万 | 6/8 | 5/8 | 4/8 | -59.8% |
| PIT unseasoned | #1 | +805.7% | 1万 → 9.06万 | +778.9% | 1万 → 8.79万 | 6/8 | 6/8 | 4/8 | -56.5% |
| PIT unseasoned | #2 | +84.3% | 1万 → 1.84万 | +77.1% | 1万 → 1.77万 | 6/8 | 6/8 | 6/8 | -45.8% |
| PIT unseasoned | Top 2 equal-weight | +432.8% | 1万 → 5.33万 | +414.4% | 1万 → 5.14万 | 6/8 | 6/8 | 5/8 | -46.3% |
| Benchmark | SPY price | +25.6% | 1万 → 1.26万 | — | — | 5/8 | — | — | — |

### Quarter-end close execution: 2024-12-31 → 2026-12-23

| Universe | Strategy | Gross return | Gross value | Net 25bp return | Net value | Positive quarters gross | Positive quarters net | Net quarters beating SPY price | Max drawdown (net) |
|---|---|---|---|---|---|---|---|---|---|
| PIT seasoned ≥365 days | #1 | +21.0% | 1万 → 1.21万 | +16.2% | 1万 → 1.16万 | 5/8 | 5/8 | 4/8 | -62.0% |
| PIT seasoned ≥365 days | #2 | +32.2% | 1万 → 1.32万 | +27.0% | 1万 → 1.27万 | 5/8 | 5/8 | 5/8 | -72.1% |
| PIT seasoned ≥365 days | Top 2 equal-weight | +29.3% | 1万 → 1.29万 | +24.3% | 1万 → 1.24万 | 5/8 | 5/8 | 4/8 | -66.2% |
| PIT unseasoned | #1 | +884.5% | 1万 → 9.85万 | +855.4% | 1万 → 9.55万 | 5/8 | 5/8 | 4/8 | -56.5% |
| PIT unseasoned | #2 | +85.6% | 1万 → 1.86万 | +78.3% | 1万 → 1.78万 | 5/8 | 5/8 | 5/8 | -48.1% |
| PIT unseasoned | Top 2 equal-weight | +463.7% | 1万 → 5.64万 | +444.3% | 1万 → 5.44万 | 6/8 | 6/8 | 4/8 | -46.9% |
| Benchmark | SPY price | +25.3% | 1万 → 1.25万 | — | — | 5/8 | — | — | — |

Chart 1 claimed #1 **17.07万 (+1,607.4%)**, #2 **2.71万 (+171.1%)**, and S&P 500 **1.26万 (+26.2%)**. The chart labels its results net of commission and runs through **2026-12-24**, one trading day after this test ends. Its 7/8 and 3/8 wins are positive quarters.

Recent drawdowns use daily closes through 2026-10-12 and the final 2026-12-23 mark. Every measured trough was on 2026-07-29, but moves between 2026-10-12 and the final date were not checked day by day.

### True PIT seasoned (≥365 days): rank #1

| Quarter | Signal | Pick | Prior-quarter return | Quarter-end execution gross | Quarter-end execution net | Next-day execution gross | Next-day execution net | SPY price, next-day timing | SPY price, quarter-end timing | Chart 1 pick |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025Q1 | 2024-12-31 | UAL | +70.2% | -28.9% | -29.2% | -28.5% | -28.9% | -4.0% | -4.6% | PLTR |
| 2025Q2 | 2025-03-31 | CVS | +50.9% | +1.8% | +1.3% | +2.4% | +1.8% | +10.1% | +10.5% | CVS |
| 2025Q3 | 2025-06-30 | GEV | +73.3% | +16.2% | +15.6% | +19.8% | +19.2% | +8.2% | +7.8% | HOOD |
| 2025Q4 | 2025-09-30 | WDC | +87.6% | +43.5% | +42.8% | +43.7% | +43.0% | +2.2% | +2.4% | WDC |
| 2026Q1 | 2025-12-31 | ALB | +74.4% | +26.9% | +26.3% | +24.0% | +23.4% | -4.1% | -4.6% | LITE |
| 2026Q2 | 2026-03-31 | LYB | +86.1% | -34.6% | -35.0% | -31.5% | -31.8% | +13.8% | +14.8% | SNDK |
| 2026Q3 | 2026-06-30 | MU | +241.7% | -7.7% | -8.2% | +6.3% | +5.8% | +2.4% | +2.1% | SNDK |
| 2026Q4 | 2026-09-30 | MRNA | +175.0% | +30.9% | +30.6% | +33.4% | +33.1% | -3.9% | -3.7% | MRNA |

### True PIT seasoned (≥365 days): rank #2

| Quarter | Signal | Pick | Prior-quarter return | Quarter-end execution gross | Quarter-end execution net | Next-day execution gross | Next-day execution net | SPY price, next-day timing | SPY price, quarter-end timing | Chart 1 pick |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025Q1 | 2024-12-31 | TSLA | +54.4% | -35.8% | -36.1% | -29.2% | -29.6% | -4.0% | -4.6% | UAL |
| 2025Q2 | 2025-03-31 | PM | +31.9% | +14.7% | +14.2% | +12.3% | +11.7% | +10.1% | +10.5% | SNDK |
| 2025Q3 | 2025-06-30 | STX | +69.9% | +63.6% | +62.7% | +77.1% | +76.2% | +8.2% | +7.8% | COIN |
| 2025Q4 | 2025-09-30 | WBD | +70.4% | +47.6% | +46.8% | +47.3% | +46.6% | +2.2% | +2.4% | WBD |
| 2026Q1 | 2025-12-31 | MU | +70.6% | +18.4% | +17.8% | +16.6% | +16.0% | -4.1% | -4.6% | SNDK |
| 2026Q2 | 2026-03-31 | DOW | +78.1% | -34.3% | -34.6% | -33.6% | -33.9% | +13.8% | +14.8% | LITE |
| 2026Q3 | 2026-06-30 | INTC | +216.4% | -13.9% | -14.3% | -5.5% | -6.0% | +2.4% | +2.1% | MU |
| 2026Q4 | 2026-09-30 | PLTR | +60.3% | +11.1% | +10.8% | +9.4% | +9.1% | -3.9% | -3.7% | VEEV |

### True PIT unseasoned: rank #1

| Quarter | Signal | Pick | Prior-quarter return | Quarter-end execution gross | Quarter-end execution net | Next-day execution gross | Next-day execution net | SPY price, next-day timing | SPY price, quarter-end timing | Chart 1 pick |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025Q1 | 2024-12-31 | PLTR | +103.3% | +11.6% | +11.0% | +12.6% | +12.1% | -4.0% | -4.6% | PLTR |
| 2025Q2 | 2025-03-31 | CVS | +50.9% | +1.8% | +1.3% | +2.4% | +1.8% | +10.1% | +10.5% | CVS |
| 2025Q3 | 2025-06-30 | COIN | +103.5% | -3.7% | -4.2% | +3.2% | +2.7% | +8.2% | +7.8% | HOOD |
| 2025Q4 | 2025-09-30 | APP | +105.3% | -6.2% | -6.7% | -12.2% | -12.6% | +2.2% | +2.4% | WDC |
| 2026Q1 | 2025-12-31 | SNDK | +111.6% | +167.6% | +167.6% | +151.7% | +151.7% | -4.1% | -4.6% | LITE |
| 2026Q2 | 2026-03-31 | SNDK | +167.6% | +257.9% | +257.9% | +193.4% | +193.4% | +13.8% | +14.8% | SNDK |
| 2026Q3 | 2026-06-30 | SNDK | +257.9% | -23.5% | -23.9% | -12.0% | -12.5% | +2.4% | +2.1% | SNDK |
| 2026Q4 | 2026-09-30 | MRNA | +175.0% | +30.9% | +30.6% | +33.4% | +33.1% | -3.9% | -3.7% | MRNA |

### True PIT unseasoned: rank #2

| Quarter | Signal | Pick | Prior-quarter return | Quarter-end execution gross | Quarter-end execution net | Next-day execution gross | Next-day execution net | SPY price, next-day timing | SPY price, quarter-end timing | Chart 1 pick |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025Q1 | 2024-12-31 | UAL | +70.2% | -28.9% | -29.2% | -28.5% | -28.9% | -4.0% | -4.6% | UAL |
| 2025Q2 | 2025-03-31 | PM | +31.9% | +14.7% | +14.2% | +12.3% | +11.7% | +10.1% | +10.5% | SNDK |
| 2025Q3 | 2025-06-30 | GEV | +73.3% | +16.2% | +15.6% | +19.8% | +19.2% | +8.2% | +7.8% | COIN |
| 2025Q4 | 2025-09-30 | WDC | +87.6% | +43.5% | +42.8% | +43.7% | +43.0% | +2.2% | +2.4% | WBD |
| 2026Q1 | 2025-12-31 | ALB | +74.4% | +26.9% | +26.3% | +24.0% | +23.4% | -4.1% | -4.6% | SNDK |
| 2026Q2 | 2026-03-31 | LITE | +90.7% | +22.1% | +21.5% | +4.8% | +4.3% | +13.8% | +14.8% | LITE |
| 2026Q3 | 2026-06-30 | MU | +241.7% | -7.7% | -8.2% | +6.3% | +5.8% | +2.4% | +2.1% | MU |
| 2026Q4 | 2026-09-30 | VEEV | +60.8% | -4.6% | -4.9% | -3.4% | -3.7% | -3.9% | -3.7% | VEEV |

Quarterly net returns above assign the cost of exiting or switching to the quarter that just ended. The initial entry cost is deducted once from cumulative net wealth and is not included in those per-quarter figures.

### What separates the chart from the point-in-time results

- **365-day seasoning only:** Chart 1’s 2025 Q1 #1 PLTR joined on 2024-09-23; 2025 Q3 #2 COIN joined on 2025-05-19; SNDK was a member for the 2026 Q1–Q3 selections (joined 2025-11-28); LITE was a member for 2026 Q2 (joined 2026-03-23); VEEV was a member for 2026 Q4 (joined 2026-05-07). None had 365 days at those signals.
- **Not members at all on the signal day:** SNDK for 2025 Q2, HOOD for 2025 Q3 (joined 2025-09-22), and LITE for 2026 Q1 (joined 2026-03-23). SNDK also had no saved trading price on 2024-12-31, the start of its 2025 Q2 selection lookback; its saved regular trading begins 2025-02-24.
- **New members just before a signal:** APP joined on 2025-09-22 and was #1 for 2025 Q4 in the unseasoned PIT universe. The chart instead selected WDC (#2 under that rule) and WBD (#3). COIN was an actual member at 2025-06-30 and ranked #1 unseasoned for 2025 Q3; the chart put HOOD first.

### Replay of the chart’s stated ticker sequence

This diagnostic holds exactly the tickers printed in Chart 1, regardless of eligibility. It is not a tradable point-in-time strategy.

| Sequence | Chart claim | Quarter-end execution gross | Quarter-end execution net | Next-day execution gross | Next-day execution net |
|---|---|---|---|---|---|
| Chart #1 sequence | +1,607.4% | +1,604.3% | +1,545.7% | +1,602.7% | +1,544.2% |
| Chart #2 sequence | +171.1% | +176.8% | +166.0% | +175.0% | +164.2% |

Several individual chart quarters differ from the saved quarter-end closes. For example, PLTR in 2025 Q1 is +14.9% in the chart and +11.6% here; LITE in 2026 Q1 is +85.2% versus +90.7%; SNDK in 2026 Q2 is +248.6% versus +257.9%. The chart does not specify enough detail to explain every difference.

Applying the saved December 24, 2026 constituent list retroactively at every signal does **not** reproduce Chart 1 exactly. For example, that universe ranks APP and RDDT above PLTR for 2025 Q1, and BE and EchoStar above WDC for 2025 Q4. Those extra results are stored in the JSON as retroactive_current, only as a diagnostic.

### Missing ranking data in Part 2

| Universe | Signal | Unranked | Members | Ranked |
|---|---|---|---|---|
| unseasoned | 2025-12-31 | Q | 503 | 502 |
| unseasoned | 2026-06-30 | FDXF, HONA | 503 | 501 |
| unseasoned | 2026-09-30 | VMRK | 503 | 502 |

All unranked PIT names were newly spun off during that lookback quarter and had no price at the beginning of the quarter. Every selected holding had execution prices in the saved sources.

## Caveats

- Stock returns are split-adjusted and price-only, excluding ordinary cash dividends. The recent eight quarters are a very short sample.
- Historical v18 values remain provisional because membership effective dates and some corporate actions are provisional.
- The historical window labeled 2015–2025 spans ten years for each phase, from its 2015 start to the corresponding month in 2025.
- Part 2 rankings use split-adjusted price returns. Applying the 432-grid WDC/SNDK spin-off ranking adjustment changes neither of the top two picks at any of the eight signals. SNDK’s November 20, 2026 8-for-1 split does not affect any selected holding in the two main Part 2 tests in 2026 Q4.
- Recent SPY is reported as price return. The saved dividend-adjusted SPY series does not extend to 2026-12-23, so a full-period recent SPY total return is not reported. Chart 1 uses the S&P 500 index as its benchmark.
- Membership data are reconstructed from public community/Wikipedia sources rather than a complete set of official S&P notices.
- Quarter-end execution assumes trading at the same close that produces the signal, which is less conservative than the standard next-trading-day execution.

## Files

- Combined data: /workspace/momentum-method/research/champion-candidates-2027/w3h3_rank1_vs_rank2.json
- Scripts, ledgers, equity curves and leg details: /workspace/momentum-method/research/champion-candidates-2027/w3h3_rank1_vs_rank2/
