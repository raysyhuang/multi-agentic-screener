# SPEC_AHIST — frozen specification for the A-hist pack and Engine 1 (Queen, 2026-12-30, Asia/Shanghai)

Research only. Capital 0. Policy `A-v1.0` exactly as signed on 2026-12-05 (`claude/prereg-20261205/PREREG.md`, `policy.json`). No new parameter, window or variant. This file fixes the implementation details that the pre-registration leaves open, so that Claude's Engine 2 can implement the same rule independently. Where this file and PREREG differ, PREREG wins.

## 1. Inputs

| File | SHA-256 |
|---|---|
| `prices.parquet` (Johnbrick123/sp500-data, rolling `data` release) | `b99e82ba903eae4014ba31ba11018fc4062306e07d6a86ba209c9911ed8d789c` |
| `members.parquet` | `d9b348568659a29f76b2ea3fb494f3d7a30126fdfd76a971f1e5367f68e60ef3` |
| `membership_intervals.parquet` | `a68fc79922980db6545d2d23e2e2ad8ac90c0a03072efeeb3dcbe1f73349998b` |
| `spinoffs.csv` (same source repo, from its git history, commit `0e1144e`) | `99f94e630890fb8684c0df616a1385a5d49bd0862e6dc2d44250e0144a4ccdb1` |

`build_ahist_pack.py` checks the three parquet hashes and stops on a mismatch. `PACK_MANIFEST.sha256` lists the inputs and every pack file and was written before Engine 1 ran. Engine 1 re-verifies it before reading anything.

## 2. Calendar

- Sessions = dates on which SPY has a row in `prices.parquet`. `trading_sessions.csv` covers 1995-12-01 to 2005-01-31 (2,307 sessions).
- Month-end `ME` = last session of a calendar month. First session of a month = first session of that calendar month.
- Holding months: 1997-01 to 2004-12 (96). Signal month-ends: 1996-12 to 2004-11 (96); 2004-12 is included for reference only.
- `signal_schedule.csv`: for each signal month `S`, `execution_date` = first session strictly after `S` (= first session of the next month), and `lookback_B10`, `lookback_B11`, `lookback_B12` = the month-ends 10, 11 and 12 positions before `S` in the ordered list of month-ends.

## 3. Universe and eligibility

- `membership_intervals.parquet` holds [start, end) spells: `start` is a member day, `end` is the first day the name is no longer a member (checked: 0 of 1,303 end dates are member days; 1,806 of 1,806 start dates are).
- A name is a member on day `d` if `start <= d` and (`end > d` or `end` is null).
- Eligible at signal `S`: member on `S`, and the spell covering `S` has `start <= S − 365 calendar days`.
- Split spells: 59 tickers have more than one spell; the smallest gap between consecutive spells is 490 days, and no gap is 0 days, so no spells are merged.
- Tickers are the source's labels (delisted names carry a `-YYYYMM` suffix; renames are already normalised by the source). No rename bridge is applied.
- Share classes are separate names.

## 4. Price basis

`prices.parquet.close` is stored on its source's own basis. The source repo's `compute_adjusted.py` (git history, commit `8911c46`) sets the basis per series from the modal `source` among rows that are not `-patch` or `-splice`: base `yahoo` means `close` is already split-adjusted; base `tiingo`, `wiki` or `crsp` means `close` is as traded. Checked on split events from 1990 to 2012: of 1,876 split events of 1.2x or more (or 0.85x or less), all but 2 follow this rule (KSU 2000-07-13 and T-200511 2002-11-19, both spin-off days handled below).

Adjusted price `P` (used for both ranking and execution):
1. Split-adjusted close `sa`: if the series base is `tiingo`, `wiki` or `crsp`, `sa_t = close_t / (product of stock_splits on rows after t)`, with `stock_splits` 0 or missing treated as 1. Otherwise `sa_t = close_t`.
2. Daily factor from `sa`: `r_sa = sa_t / sa_{t−1}`. Daily factor from the source's adjusted close: `r_adj = adj_close_t / adj_close_{t−1}`.
3. Event days, where the factor is `r_adj` instead of `r_sa`:
   - the (ticker, date) is listed in `spinoffs.csv`; or
   - no dividend is recorded that day and `|r_adj / r_sa − 1| > 0.005` (a distribution in kind or share conversion that `adj_close` books at the holder's return, e.g. MS 1997-06-02); or
   - a distribution is recorded and is more than 10% of the prior split-adjusted close (special distribution; includes spin-offs the source booked as a dividend, e.g. KSU 2000-07-13).
   On every other day the factor is `r_sa`, so ordinary cash dividends are excluded.
4. `P` = cumulative product of the daily factors along the ticker's own rows.
- Check: on all 24,583 dividend rows from 1994-06 to 2005-01, `r_adj / r_sa` equals `1 + dividend / sa` within 1%, so on dividend days `adj_close` differs from the split-adjusted price return only by the recorded dividend.
- In 1994-06 to 2005-01 this marks 68 spin-off / distribution-in-kind days and 36 special-distribution days (`adjustment_events.csv`). The 10% cut is a data-classification threshold for "special", not a strategy parameter; it is listed here so Engine 2 uses the same one.
- `rank_prices_month_end.csv.gz` (`ticker, month_end, rank_price, price_source, series_base`): `rank_price` = `P`. Rows: every member on each month-end 1995-12 to 2004-12, plus the B10/B11/B12 points of every eligible name (4 eligible lookback points fall before the name entered the index; the price series exists there).
- `execution_daily_closes.csv.gz` (`ticker, date, close, source`): `close` = `P`, 1996-12-31 to 2005-01-31, for every name eligible at any signal. 18 sessions missing inside a series span are filled with the prior value, `source = carried-gap-fill`.

## 5. Ranking

At signal `S`, for each eligible name and each W in {10, 11, 12}: `ret_W = P(S) / P(B_W) − 1`.
- Sort by `ret_W` descending, ties by ticker ascending (byte order of the label). Rank = position in that order, starting at 0.
- Score = mean of the three ranks. A name missing any of the three prices is unranked (none in this pack).
- Order by score ascending, ties by ticker ascending. Rule A picks the first 20.

## 6. Portfolio: 12 staggered tranches

- 12 tranches, each starting with 1/12 of capital. Composite value = sum of tranche values.
- Holding-month index j = 0 for 1997-01, …, j = 95 for 2004-12.
- All 12 tranches are bought at the close of 1997-01-02 (execution after the 1996-12 signal), as in Claude's breadth engine (`breadth_study.py`: every tranche is bought at the first date).
- Tranche `off` (0..11) rebalances at the execution date of holding month j when j >= 1 and `(j − off) mod 12 == 0`. So tranche 0 rebalances each January, tranche 1 each February, and so on. The signal used is the month-end before that execution date.
- Execution price = `P` at the close of the execution date.
- Within a tranche, at each rebalance the selected names are reset to equal weight. Between rebalances weights drift.

## 7. Costs

- c = 0.0025 per side on traded value.
- At a rebalance: `E0` = cash + sum of holdings marked at the execution close. Post-cost equity `Ep` solves `Ep = E0 − c × Σ_i |T_i − h_i|` over the union of old and new names, where `h_i` is the pre-trade value and `T_i = Ep / N` for each selected name that can be bought (N = number of selected names). Iterate from Ep = E0 until the change is below 1e-15.
- Cash left = `Ep − Σ T_i`.
- Terminal: at the 2004-12-31 close all holdings are sold and charged c.
- No fee on a delisting cash-out.

## 8. Delisting and missing execution prices

- A held name whose series ends is converted to cash at its last available `P` on the next session, and the cash stays uninvested until the tranche's next rebalance (`series_info.csv`: `delisted_flag`, `cash_out_date` = last date).
- A selected name with no `P` on the execution date is not bought; its 1/N stays in cash until the tranche's next rebalance (documented cash-out). No substitution.
- Stock-for-stock deals are not followed into the acquirer: the target's series ends and the position is cashed at its last close. This matches the month-end proxy engine used for the breadth study, and is a stated simplification against the frozen-pack SPEC section 7.

## 9. Benchmark

Equal-weight eligible universe, same engine: same tranches, dates, costs, cash-out and terminal rules, but each tranche holds every eligible name at its signal, equal weight.

## 10. Monthly returns and gates

- Month-end value of the composite, from 1996-12-31 (value 1, all cash) through 2004-12-31 (after the terminal fee).
- Monthly return for holding month m = value at month-end m / value at the previous month-end − 1. 96 returns.
- Active = Rule A net − benchmark net.
- Gate 1: mean active > 0 and the lower bound of the 95% interval > 0. Interval: moving block bootstrap, block 12 months, 10,000 draws, `numpy.random.default_rng(20261205)`; each draw takes `ceil(96/12) = 8` blocks whose starts are drawn uniformly from 0..84 (`rng.integers(0, n − block + 1, size=8)`), concatenated and cut to 96; bounds are the 2.5 and 97.5 percentiles (`numpy.percentile`, linear).
- Gate 2: pooled t-statistic of active returns over A-hist plus 2005-2024 >= 2.0. The 2005-2024 active series is not in this pack, so Engine 1 records gate 2 as not evaluated.
- Gate 3: month-end maximum drawdown of Rule A is no more than 10 points deeper than the benchmark's. Drawdown peak starts at the 1996-12-31 value.
- FAIL if A-hist mean active <= 0; PASS only if all three gates hold; otherwise UNPROVEN.

## 11. Outputs (sealed)

`engine1_sealed/picks_by_signal.csv` (signal_month, rank, ticker; 97 signals × 20), `monthly_returns.csv` (holding_month, month_end, rule_a_net, ew_eligible_net, active; 96 rows), `summary_gates.json`. None is opened or posted until Engine 2 has been reconciled with Engine 1 (PREREG 5.2(3), 5.2(4)).
