# DRAFT, NOT APPROVED — PRE-REGISTRATION: MAS-Panic v1.0 (stressed-market washout, 10-session hold)

Drafted by Claude, 2026-12-21. Paper only. Capital 0. Not wired into Sniper alerts or any order route.
Not binding until Ray approves in chat and the file is committed with its SHA-256. Any rule change after that starts a new cohort (v1.1).

## 1. Why this exists

Exploratory study of 2026-12-20 (spec sha256 b7cab849e2ca0939bbdeb6df6240071aade3e70455059b8af5dd092f98393cfa), Nasdaq-100 members, 2007-2026.
Of 11 price-and-volume conditions, this was the only one with a positive edge over volatility-matched peers:

| 10 sessions after the signal | Signal | Matched peers | Difference (95%) |
|---|---|---|---|
| Average return | +1.02% | +0.09% | +0.93 (+0.41 to +1.66) |
| Closed +10% or better | 17.5% | 12.3% | +5.3 (+3.2 to +7.1) |
| +10% before -5% | 26.4% | 21.0% | +5.3 (+2.6 to +8.9) |
| Bracket P&L (+10/-5) | +0.70% | +0.15% | +0.55 (+0.10 to +1.16) |

3,017 signals on 415 dates. Gross of costs.

Known weaknesses, stated up front:
- t = 2.9, the only hit among 11 tests. One chance hit was expected.
- Not uniform: about +2% in 2008, 2011, 2018, 2022; about zero in 2016, 2020, 2025; negative in 2009 and 2010.
- Tested with entry at the signal close. This sleeve enters at the next open. That gap is untested.
- Large caps only. In-sample. This forward test is the first out-of-sample evidence.

## 2. Frozen rules

Universe: Nasdaq-100 members on the signal date. Nothing else in cohort A.
Signal, evaluated after the close of session t, all three true:
1. VIX close on t >= 25.00.
2. 5-session return C[t]/C[t-5]-1 <= -2.5 * sigma_d(t-5) * sqrt(5), where sigma_d is the standard deviation of the 60 daily log returns ending at t-5.
3. The stock has a valid sigma_d(t) and traded on t.

Entry: open of t+1. Also record the close of t (the tested entry) for every signal.
No re-entry in the same ticker while a position from an earlier signal is open.

Two ledgers per signal, both recorded, never pooled:
- H (primary): hold to the close of the 10th session after entry. No stop, no target.
- B (secondary): +10% target, -5% stop from entry, time exit at the 10th close. Gap-through fills at the open. Target and stop inside one bar counts as stop first.

Costs: 0.20% round trip deducted in the net columns.
All signals go in the ledgers, equal weight. One-pick overlay, if used: the signal with the largest drop in sigma units; ties by ticker alphabetically.

Controls, frozen at signal time: the 5 same-date Nasdaq-100 members closest in log 60-day volatility, within 0.25, that do not meet rule 2. Same entry, same exits. Stored as paper counterfactuals.

Shadow ledger C (the negative half): the same rule 2 with VIX < 25, recorded with controls, never traded. Study result: -0.39% (-0.79 to -0.03).

Tags recorded but not used as filters in v1.0: earnings reaction session on t or within the hold, VIX level, drop size in sigma, sector.

## 3. Records

Per signal: run id, config hash, data provider and fallback flag, signal date, VIX source and value, entry and exit prices and dates for H and B, the five control tickers and their outcomes.
Append-only. A missed session is logged as missed, not back-filled.

## 4. Gates, fixed now

An episode is a run of sessions with VIX >= 25, separated from the next by at least 20 sessions below 25.
- Integrity review only: 30 closed signals. Check fills, data, control matching. No performance conclusion.
- Performance reading: at least 150 closed signals across at least 3 episodes.
  PASS: mean of (signal minus matched controls) on ledger H net return > 0, with the block-bootstrap 95% lower bound above 0.
  FAIL: that mean <= 0.
  Otherwise: INCONCLUSIVE, keep recording.
- No capital decision follows from PASS alone. It authorises a sizing and execution design, nothing more.

Expected pace: signals appeared on about 8% of sessions historically, in clusters. Three episodes may take a year or more. A quiet year yields nothing, and that is a valid outcome.

## 5. Out of scope

Changing Sniper's holding period to 7-10 sessions is a separate change. It needs its own backtest in the MAS engine (time stop 10, trail widened to match) and its own cohort. Nothing here licenses it.
