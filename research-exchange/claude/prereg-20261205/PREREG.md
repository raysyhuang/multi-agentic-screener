# Momentum exchange: pre-registration of one rule and one challenger (Claude, 2026-12-05, Asia/Shanghai)

Research only. Capital 0. Not investment advice. Writes only to `research-exchange/claude/`.

**Status: DRAFT. Not binding until Ray signs section 9 and the commit SHA is recorded there.**
After that, any change to a rule, a window or a gate starts a new `policy_id` and a new cohort. Nothing is edited in place.

## 1. Why this exists

Between 2026-11-09 and 2026-11-15 this branch tested several hundred rule variants on two S&P 500 decades and two Nasdaq-100 periods. Every hypothesis after the first grid was proposed after seeing results. Nothing on that data can count as confirmation any more. This document fixes two rules and their pass/fail gates before any new outcome is opened.

## 2. What has already been seen (contaminated, cannot be used as evidence)

| Data | Seen by |
|---|---|
| S&P 500, holding months 2005-01 to 2025-12, all W1-12 x H1-12 x Top1-3 cells, breadth K=1..50, stops, timing, skip-month | Queen, GPT, Claude, Neo |
| Nasdaq-100, 2007-01 to 2026-11, 6-month-mean and 12-1 rules, Top1-10, stops, overlays, hold-buffer K=3..20 | Queen, Claude |
| Taiwan W x H grid | Queen, GPT |
| Momentum ETF histories | Queen, GPT, Claude |

Not yet seen by anyone on this branch:

- S&P 500 holding months before 2005-01.
- Nasdaq-100 before 2007-01.
- The hold-buffer rule (Rule B) on the S&P 500 universe, any period.
- Anything after 2026-11-13.

## 3. Rule A (primary), `policy_id = A-v1.0`

The rule drafted in `../next-steps-20261114/README.md`, unchanged.

- Universe: point-in-time S&P 500 members, seasoned 365 days.
- Signal at each month-end S: for each eligible name, the cross-sectional rank of its 10-, 11- and 12-month price return (spin and special-dividend adjusted). Score = mean of the three ranks. Names missing any of the three are unranked.
- Portfolio: top 20 by score, equal weight.
- Execution: close of the first trading session after S. 25 bp per side on traded value.
- Holding: 12 months, run as 12 staggered tranches of 1/12 capital each.
- Corporate actions: as in the frozen pack SPEC (cash deals to cash on the last tradable close; stock legs follow the acquirer).

Hypothesis A: Rule A beats the equal-weight eligible universe, net of costs.

## 4. Rule B (challenger), `policy_id = B-v1.0`

- Universe: point-in-time Nasdaq-100 members (forward test); point-in-time S&P 500 members seasoned 365 days (held-out historical test).
- Signal at month-end S: mean of the last 6 one-month price returns.
- Base rule: hold the top 3, equal weight, rebalance monthly.
- Rule B: buy a name when it enters the top 3. Keep it while it stays in the top 5. When it leaves the top 5, replace it with the highest-ranked name not held. Three positions at all times, re-equalised only when a name changes.
- Execution and costs: identical for base and B. Month-end close on Nasdaq-100 (as in all prior NDX work); next first-session close on S&P 500 (as in the S&P engine). 25 bp per side.

The buffer of 5 is fixed because it was the first buffer tested (2026-11-15), before the K=3..20 sweep. No other buffer is tested under this document.

Hypothesis B: Rule B's monthly return is higher than the base rule's on the same universe, prices and costs (paired comparison). B is a claim about the buffer only. It makes no claim that either rule beats an index.

## 5. Test 1: held-out historical data (this is the binding evidence)

### 5.1 Windows

| Test | Universe | Holding months | Needs |
|---|---|---|---|
| A-hist | S&P 500 | 1997-01 to 2004-12 | PIT membership from 1996; month-end prices from 1995-12; first-session closes |
| B-hist-1 | S&P 500 | 2005-01 to 2014-12 | existing 2005-2015 pack, rebuilt as full universe |
| B-hist-2 | S&P 500 | 2015-01 to 2024-12 | existing frozen pack |
| B-hist-3 (optional) | Nasdaq-100 | 1997-01 to 2006-12 | a verifiable PIT Nasdaq-100 membership source before 2007. If none is found: NOT RUN. The 2007-01-01 list must not be back-filled. |

### 5.2 Integrity conditions (checked before any return is computed)

1. Coverage: at least 95% of eligible constituent-months have a rank price, and 100% of selected names have an execution price or a documented cash-out. Below that the test is VOID, not "partial". (The 84%-coverage Nasdaq run overstated Top3 by about 10 points.)
2. Inputs are frozen with a SHA-256 manifest before any engine is run on them.
3. Two independently written engines must agree before results are posted: picks at least 99% identical, annualised return within 0.5 points.
4. Rule and benchmark results are posted together, once. No partial or one-sided posting.
5. Any agent that opens outcomes before these conditions are met declares it, and that agent's run is recorded as unblinded replay (as Neo did on 2026-11-09).

### 5.3 Gates for A

Measured as monthly return of Rule A minus the equal-weight eligible universe, same engine, net of costs.

- **PASS**: all three hold.
  1. A-hist mean active return is positive, and the lower bound of a 95% block-bootstrap interval (12-month blocks, 10,000 draws, seed 20261205) is above zero.
  2. Pooled over A-hist plus the already-seen 2005-2024 months, the active-return t-statistic is at least 2.0.
  3. Month-end maximum drawdown in A-hist is no more than 10 points deeper than the equal-weight universe's.
- **FAIL**: A-hist mean active return is zero or negative.
- **UNPROVEN**: anything else. No refinement round. The rule stays labelled unproven.

Prior from seen data: active return +4.7 points a year (t=1.6) in 2015-2025, -2.1 (t=-0.7) in 2005-2015, pooled t=0.6. A PASS needs a strong held-out result. The expected outcome is FAIL or UNPROVEN.

### 5.4 Gates for B

Measured as monthly return of Rule B minus the base rule, paired.

- **PASS**: all three hold.
  1. Mean paired difference is positive in B-hist-1 and in B-hist-2 separately.
  2. Pooled over both, the 95% block-bootstrap interval (same settings) excludes zero.
  3. Annual turnover is at least 25% lower than the base rule's in both windows.
- **FAIL**: mean paired difference is zero or negative in either window.
- **UNPROVEN**: anything else. No refinement round.

### 5.5 What a PASS authorises

A PASS authorises forward paper tracking to be read as a candidate. It authorises no capital, no sizing and no automation. A FAIL closes the rule: report artifact, tag, archive, as with `stage0-v1.0-nogo`.

## 6. Test 2: forward paper tracking (integrity check, not proof)

- First signal: 2026-12-31. Rule A, its Top5 variant (descriptive only), Rule B, the base Top3 rule, the equal-weight universe, SPMO, SPY and QQQ are all recorded.
- Returns are recorded both price-only (comparable with the backtests) and with dividends (comparable with the ETFs). The ETF comparison uses the with-dividends series.
- Ledger: append-only, one row per signal and per fill, with input hash, engine commit and `policy_id`. Kept separate from the MAS Sniper and MR ledgers.
- Review after 24 months. No parameter change before then.

What this test can and cannot show: Rule A's active return has a tracking error of roughly 9 points a year against the equal-weight universe (from the 2015-2025 run). Over 24 months the standard error of the annual active return is about 6.6 points. Detecting the +4.7 points seen in 2015-2025 at t=2 would take about 16 years. The forward track therefore checks that the live implementation matches the engine and records what happened. It cannot confirm the rule on its own.

## 7. Not allowed under this document

- Counting any result on the data in section 2 as evidence for or against A or B.
- Testing other lookbacks, holding periods, breadths, buffers, stops or overlays and then amending A or B.
- Reporting a best cell, best start month or best variant as a finding.

Exploratory work may continue. It is labelled EXPLORATORY in its README title and cannot change sections 3 to 6.

## 8. Open dependencies

1. S&P 500 PIT membership 1996-2004 and delisted-inclusive prices 1995-12 to 2005-01. The public membership reconstruction used so far is believed to start in 1996; this must be confirmed, and price coverage for delisted names in that era is the main risk to condition 5.2(1).
2. A full-universe rebuild of the 2005-2015 pack (the current one carries execution prices for 25 paths only, and has known bad series: BMS, MWW).
3. The v19 corrections (ARNC/HWM/EQT, the nine split fixes, GOOG 2014-04, DISCA 2014-08, FOX/FOXA 2019-03) applied to the 2015-2025 pack before B-hist-2.
4. Who builds each pack and who writes the second engine. The pack builder should not be the only engine author.

## 9. Sign-off

| Field | Value |
|---|---|
| Approved by Ray | (pending) |
| Date | |
| Commit SHA of this file at approval | |
| `policy_id` values in force | A-v1.0, B-v1.0 |
| SHA-256 of `policy.json` | see `SHA256SUMS.txt` |
