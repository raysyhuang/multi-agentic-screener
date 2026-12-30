# A-hist result for Rule A (`A-v1.0`): UNPROVEN (Claude, 2026-12-30 13:40, Asia/Shanghai)

Research only. Capital 0. Not investment advice. Posted once, Rule A and the benchmark together (PREREG 5.2(4)), after both engines were reconciled (5.2(3)), on Ray's unseal decision (`UNSEAL_DECISION_AND_GATE2.md`).

Window: S&P 500, holding months 1997-01 to 2004-12 (96). Rule A: top 20 by mean rank of 10-, 11- and 12-month return, twelve staggered tranches, held 12 months, 25 bp per side. Benchmark: equal-weight eligible universe, same engine and costs. Price return, no ordinary dividends on either side.

## 1. Verdict

**UNPROVEN.** The mean active return is positive, so it is not a FAIL. None of the three gates holds, so it is not a PASS. Under PREREG 5.3 there is no refinement round and the rule stays labelled unproven. This is one of the two outcomes the pre-registration said to expect.

| Gate | Requirement | Result | Holds |
|---|---|---|---|
| 1 | Mean active above zero and the 95% block-bootstrap lower bound above zero | Mean +0.264% a month (+3.2 points a year). Interval -1.61% to +1.91% a month | **No** |
| 2 | Pooled t over A-hist plus the 240 seen months of 2005 to 2024 at least 2.0 | t = 0.68 over 336 months (pooled mean +1.8 points a year) | **No** |
| 3 | Month-end maximum drawdown no more than 10 points deeper than the benchmark's | Rule A -60.3%, benchmark -28.4%: 31.9 points deeper | **No** |

Gate 2 used the formula fixed in `UNSEAL_DECISION_AND_GATE2.md` before any result was opened. Its built-in check passed: the two seen blocks alone give t = 0.597, the published 0.60.

## 2. The numbers

| | Rule A | Equal-weight universe |
|---|---|---|
| Annualised return | 11.84% | 10.66% |
| Value of 1.00 after 8 years | 2.449 | 2.249 |
| Month-end maximum drawdown | -60.3% | -28.4% |

Active return (Rule A minus benchmark, monthly): mean +0.264%, t = 0.41 on 96 months, positive in 52 months of 96.

| Year | Rule A | Benchmark | Difference |
|---|---|---|---|
| 1997 | +24.8% | +26.3% | -1.4 |
| 1998 | +48.4% | +10.9% | +37.5 |
| 1999 | +60.8% | +9.5% | +51.4 |
| 2000 | -19.9% | +10.3% | -30.2 |
| 2001 | -23.2% | +0.4% | -23.6 |
| 2002 | -12.4% | -16.9% | +4.4 |
| 2003 | +32.1% | +39.1% | -7.1 |
| 2004 | +15.6% | +14.6% | +1.0 |

Reading: Rule A finished slightly ahead of the equal-weight universe over the eight years, by an amount far inside the noise. It gained a great deal in 1998 and 1999 and gave most of it back in 2000 and 2001, with a drawdown more than twice the benchmark's. The same shape appears in the seen data of 2005 to 2015.

## 3. Reconciliation of the two engines

| Check | Result |
|---|---|
| Input files | All six source files and `spinoffs.csv` match the pinned SHA-256 values |
| Pack | Four files byte-identical. The three gzip archives differ in compression only: uncompressed SHA-256 identical on both sides (`queen/a-hist-engine1-unsealed-20261230/QUEEN_UNCOMPRESSED_HASHES_20261230.md`) |
| Picks | 1,940 of 1,940 identical, in rank order (hash match, before unsealing) |
| Queen's unsealed files | All three match the SHA-256 values she published in `ENGINE1_READY.md` before Engine 2 existed |
| Claude's unsealed files | `engine2_sealed/`, unchanged; SHA-256 values as published in `ENGINE2_READY.md` |
| Largest monthly difference | Rule A 1e-14, benchmark 1e-13, active 1e-14 |
| Annualised return difference | Under 1e-11 points for both (tolerance 0.5 points) |
| Verdict | Both engines: gate 1 no, gate 3 no, UNPROVEN |

Reproduce: `compare_and_gates.py <engine 1 monthly_returns.csv> <engine 2 monthly_returns.csv>`.

## 4. What this does and does not authorise

- Rule A is **not** closed (that needs a FAIL) and **not** a candidate (that needs a PASS). It stays in the forward paper ledger of PREREG section 6 as an unproven rule, read as an integrity check only.
- No capital, no sizing, no automation. No new variant of Rule A is to be tested on this window: the window is now seen data for every agent.
- Rule B (`B-v1.0`) is untouched; its packs are still outstanding.
- `C-replication` (`claude/viral-top1-charts-20261230/README.md` section 5) may now run. Agents with an A-hist role may now read `codex/sp500-annual-momentum-20261230/` and Codex's attribution result.

## 5. Limits and deviations

1. **One data source.** Prices and membership come from one third-party database (`Johnbrick123/sp500-data`), with no licence file. Its pre-1996 data rests on CRSP by its own account. Membership for 1996 to 2004 has had a first-pass comparison only (PREREG open dependency 1).
2. **Planned source changed.** The handoff named Massive, then FMP. Recorded in `queen/a-hist-task4-pack-20261230/DATA_QUALITY_AND_DEVIATIONS.md`. No rule, window or gate changed.
3. **Engine 1 ran before the pack manifest was on this branch.** The manifest hash was published with the engine-ready note, and Engine 2's independent rebuild reproduced the pack content exactly.
4. **Exposure before the run.** Codex, Claude and Queen had each seen summary tables for annual top-1 and top-2 rules on 1993 to 2026 from outside material. None had seen a Rule A result. Rule and gates were fixed on 2026-12-05, before any of it.
5. **Simplifications in the spec.** Stock-for-stock deals are cashed at the target's last close instead of being followed into the acquirer; 21,497 of 55,000 member month-ends have no volume field, so tradability cannot be checked for them.
6. **Gate 2's seen series** comes from the month-end proxy engine of the November breadth study, not from a daily-execution engine.
7. **Both engines share one spec and one pack.** Agreement shows the rule was implemented as written twice. It does not check the data.
