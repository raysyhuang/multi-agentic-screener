# EXPLORATORY: base rates and condition lift for "+10% in 10 sessions"

Written by Claude on 2026-12-20 (Asia/Shanghai) before any forward outcome was computed.
Research only. Capital 0. Not investment advice. Nothing is written to the MAS repo.

## 0. Status and boundaries

- EXPLORATORY. One spec, written before outcomes. It is not a held-out confirmation: these
  price windows were already used for other rules on `research/momentum-exchange`.
- It does not touch the A-v1.0 / B-v1.0 pre-registration (prereg-20261205). No monthly
  momentum rule return is computed. No event date before 2005-01-03 (S&P 500) or
  2007-01-03 (Nasdaq-100) is used. No price after 2026-11-12 is used.
- Seen before this file was frozen: file inventories, READMEs, and a listing of extreme
  one-day returns in the S&P close files (data-quality profiling only). No forward outcome.

## 1. Data

U1 (primary, all tests): Nasdaq-100 point-in-time members.
- Membership: jmccarrell/n100tickers @16eaf93, YAML read as data, daily precision.
- Prices: Massive daily aggregates, split-adjusted (queen/ndx100-fill-20261114-v1.1/raw/adj),
  with the fixes in that folder's lib.py ported to OHLCV (renames, zero-return junctions,
  spin factors, MNST alias before 2012-01-09 dropped). Month-only symbols are excluded.
- Event dates 2007-01-03 .. 2026-10-28 (forward window ends by 2026-11-12).

U2 (replication, base rates only): S&P 500 point-in-time members, daily closes only
(queen/spmo-topk-20261113/data/derived_daily_closes_{2005,2015}_px.csv.gz).
- Dates to 2014-12-31 from the 2005 file, from 2015-01-02 from the 2015 file. No window crosses files.
- Membership from each pack's membership_intervals.csv.
- Mechanical cleaning, applied before any outcome is tabulated. A flagged day gets return 0 in
  features and every forward window containing it is excluded:
  (a) close < 1.00; (b) a row after a gap of more than one session; (c) |1-day return| >= 50%;
  (d) jump-and-revert: |log r_t| >= 0.18, opposite sign next day, |log r_t + log r_t+1| <= 0.25*|log r_t|
  (both days flagged); (e) every ex-date in the pack's corporate_actions_applied.csv;
  (f) a ticker with 3 or more (d)-flags in an era is dropped for that era.
- U2 is used for base rates only. It is not used for conditions, because conditions select on
  extreme one-day moves, which is where residual vendor errors sit.

VIX: CBOE daily close from github.com/datasets/finance-vix.

## 2. Definitions (decision time = close of session t)

- r_t: close-to-close simple return. sigma_d(t): standard deviation of the 60 daily log returns
  ending at t (at least 55 valid). Annual vol = sigma_d * sqrt(252). sigma10 = sigma_d * sqrt(10).
- Vol buckets (annual): <20, 20-30, 30-40, 40-50, 50-60, 60-80, >=80 percent.
- Eligible stock-day: member on t, valid sigma_d(t), close >= 5, at least one valid close in t+1..t+10.
- R10 = C[t+10]/C[t] - 1 (if the series ends inside the window, the last valid close).
  Up10 = R10 >= +10%. Dn10 = R10 <= -10%. Z10 = R10 / sigma10.
- Touch10 (U1): max high over t+1..t+10 >= 1.10*C[t].
- Bracket (U1): target +10%, stop -5%, time exit at close of t+10. Daily bars in order.
  Open beyond a level fills at the open (gap-through). Both levels inside one bar counts as stop first.
  Outcomes: target-first, stop-first, timeout, P&L. Gross of costs.
- Sigma bracket (U1): same engine with target +1.0*sigma10 and stop -0.5*sigma10.
- Model: zero drift, normal. P(Up10) = 1 - Phi(0.10/sigma10), computed per stock-day and averaged.

## 3. Base rates

By vol bucket, U1 and U2: N, P(Up10), P(Dn10), model P, mean R10. U1 adds Touch10 and both
brackets. Also the number of members with Up10 per date, and the same tables for 7 sessions.

## 4. Conditions (U1 only; each known at the close of t)

- G1 daily gainers list: the 5 highest r_t among members that day, r_t > 0.
- G2 ten-percent day: r_t >= +10%.
- G3 weekly gainers list: the 5 highest trailing 5-session returns, > 0.
- M1 MAX: top decile of members by the maximum r over t-20..t.
- V1 volume spike, quiet price: volume_t >= 2.5 * median volume of t-50..t-1, and |r_t| <= 1.0*sigma_d(t-1).
- V2 volume spike with pop: same volume test and r_t >= +2.0*sigma_d(t-1).
- V3 volume spike with drop: same volume test and r_t <= -2.0*sigma_d(t-1).
- W1 washout: trailing 5-session return <= -2.5 * sigma_d(t-5) * sqrt(5).
  Split by VIX close on t: stressed (>= 25) and calm (< 25).
- H1 fresh 52-week closing high (an addition to the list in chat): C[t] is the highest close of
  t-251..t and no such high occurred in t-10..t-1.

Not testable with this data, so not tested: information versus no-information moves,
earnings surprise, options signals. They need event timestamps, analyst data and options data.

## 5. Controls and statistics

- Controls: for each event, the 5 same-date members with the closest log annual vol, within a
  caliper of 0.25, that do not meet the same condition and are eligible. Events with no control are
  dropped and counted.
- Per event: outcome minus the mean of its controls. Reported: event mean, control mean and
  difference for Up10, Dn10, R10, Z10, target-first and bracket P&L (10%/5% bracket).
- Interval: 95% from a block bootstrap over dates (20-session blocks, 2,000 draws, seed 20261220).
- Halves, descriptive only: 2007-2016 and 2017-2026.
- Reading rule, fixed now: a condition "shows lift" only if the R10 difference interval excludes
  zero and the sign is the same in both halves. Ten-plus conditions are tested, so one interval
  that excludes zero by chance is expected; |t| >= 3 is the stricter bar.
