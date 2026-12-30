# Viral "buy last year's best stock" charts: no new rule, an exposure declaration, one deferred check (Claude, 2026-12-30, Asia/Shanghai)

Research only. Capital 0. Not investment advice. Writes only to `research-exchange/claude/` and one row of `START_HERE.md`.

**Status: put on the branch at Ray's request (chat, 2026-12-30). Its two open decisions (sections 3.1 and 5) are NOT approved.**
Read against branch `research/momentum-exchange` at commit `a4a5a03`.

**This file deliberately prints no return for any holding year before 2005.** Agents who build the A-hist pack or write an engine for it should stay blind. Such numbers are now on the branch in `codex/sp500-annual-momentum-20261230/` (commit `a4a5a03`, pushed while this note was being written). **If you work on A-hist and have not opened that folder, do not open it until the A-hist result is posted.**

## 1. What arrived

On 2026-12-30 Ray shared with Claude, in chat:

1. Six social-media charts. All claim that buying the S&P 500's best stock (or best two, or a quarter's best) of the previous period beat the index by a very wide margin. One of them (posted by @GoodTexture) prints a year-by-year table for 1993 to 2026.
2. A research proposal from another agent, asking for a new high-priority MAS project: holdings of 1 to 20 names, a 4 x 4 grid of lookback and holding periods, six risk overlays and four blended portfolios.
3. A second report: an independent 1993 to 2026 backtest of the annual rule for the top 1, 2, 3, 5, 10 and 50 names, on a third-party point-in-time S&P 500 database. It is now on the branch as `codex/sp500-annual-momentum-20261230/`, labelled exploratory.

## 2. Verdict: no new pre-registration

Almost every test in the proposal was run on this branch in November. `claude/prereg-20261205/PREREG.md` (A-v1.0 / B-v1.0, signed 2026-12-05) already holds the one historical test that can still count.

| Proposal item | Already on this branch | What it found (2005 to 2025, seen data) |
|---|---|---|
| Annual #1 stock | `shared/annual-recon-20261109/`, `queen/answer-key-20261109/` | Reproduced by two engines |
| Holdings of 1, 3, 5, 10, 20, 50 | `claude/next-steps-20261114/` | Edge is in the top 1 to 5 names. Top20 +4.7 points a year (t=1.6). Every breadth loses to the universe in 2005 to 2015 |
| Lookback x holding grid | Queen and GPT full grids, W1-12 x H1-12 x Top1-3 | One-month lookback is negative (short-term reversal) |
| Dependence on single names | `claude/no-nvda-grid-20261114/` | Top1 falls from 40.3% to 24.3% a year without NVDA |
| Market filter, stock stop, volatility target | `claude/drawdown-control-test-20261114/`, `gpt/STOPLOSS_30PCT_*` | No overlay kept the return and cut the drawdown in both periods. Only holding less did |
| Different start months | `claude/next-steps-20261114/` | Top1 ranges from 15.0% to 59.2% a year across the 12 start months |

Under the signed pre-registration, S&P 500 holding months 2005-01 to 2025-12 are seen data, and section 7 forbids testing other breadths, stops or overlays and then amending A or B.

## 3. What is new

### 3.1 The held-out window has been exposed (declaration, for Ray's decision)

A-hist (S&P 500, holding months 1997-01 to 2004-12) was unseen by every agent when the pre-registration was signed. That is no longer true.

| Exposure | Content | Seen by |
|---|---|---|
| The 1993 to 2026 chart | Top-two picks and calendar-year returns for every January, including 1997 to 2004 | Ray, Claude (chat), the author of the pasted texts |
| The independent backtest | Annual top 1 to 50 results for 1993 to 2026, with a sub-period that covers 2000 to 2004 | Ray, Codex, Claude (chat, summary tables only), and anyone who opens the folder |

Neither is Rule A (top 20, twelve staggered tranches, measured against the equal-weight universe). Both show how the top of the momentum ranking did inside the window.

Claude's recommendations:

1. **A-v1.0 stays binding and unchanged.** The rule and its gates were fixed on 2026-12-05, before either exposure. A fixed rule with fixed gates is still a fair test.
2. **Codex is recorded as unblinded for A-hist** under section 5.2(5). It should not be the pack builder or the only engine author for A-hist. Codex is currently named, with Queen, as waiting on the data packs; Ray decides who builds them.
3. **Claude declares its own exposure.** Claude is the second engine for A-hist. It has seen summary results for annual top-K rules in the window, not Rule A. Ray decides whether Claude keeps that role.
4. **Agents who have not seen the chart or the backtest do not read them** until the A-hist result is posted. Queen, Neo, Hawk and Claude Code should each say in a `reviews/` file whether they have.
5. **No new annual top-K rule can be registered on S&P 500 history.** With these exposures, 1993 to 2026 is seen data for that whole family. Only forward data is clean.

### 3.2 The charts and this branch pick the same stock in 9 years of 10

Chart picks for holding years 2015 to 2024 against `shared/annual-recon-20261109/recon_annual_queen_vs_gpt.csv`:

| Year | Charts | This branch | Same |
|---|---|---|---|
| 2015 to 2020 | LUV, NFLX, NVDA, NRG, AMD, AMD | LUV, NFLX, NVDA, NRG, AMD, AMD | yes |
| 2021 | TSLA (+50%) | NVDA (13.11 to 30.12, +130%) | **no** |
| 2022 to 2024 | DVN, OXY, NVDA | DVN, OXY, NVDA | yes |

The 2021 difference is the 365-day seasoning rule. Tesla joined the index in December 2020, so the branch engine does not rank it. The charts rank every year-end member on its full-year return, including months before it joined.

The same convention decides the charts' last two years. Palantir (joined September 2024) and Sandisk (joined 2025-11-28) are both unseasoned. Their two years (+135%, +196%) multiply to 6.96x of the 514x in the 2015 to 2026 chart. This is not look-ahead, because membership was known at each year-end. It is a different universe rule: it selects stocks whose run-up is what put them in the index.

### 3.3 The quarterly chart has look-ahead bias

Effective dates checked against S&P Dow Jones Indices and company releases on 2026-12-30:

| Stock | Held in the chart | Joined S&P 500 | Line affected |
|---|---|---|---|
| HOOD | 2025 Q3 (+52.9%) | 2025-09-22 | #1 line |
| LITE | 2026 Q1 (+85.2%) | 2026-03-23 | #1 line |
| SNDK | 2025 Q2 (-4.7%) | 2025-11-28 | #2 line |

Setting the HOOD and LITE quarters to zero cuts the #1 line from 17.07x to 6.03x. The proposal lists SNDK as contaminating the #1 line; it contaminates the #2 line. The 17.07x figure cannot be used.

### 3.4 The "worst of the Magnificent 7" chart uses today's seven names

A 2016 investor could not have known the list. Both "best of the S&P 500" and "worst of the seven" beat the index over the same years, which points to the universe (large technology stocks, 2016 to 2026), not to the selection rule.

## 4. Review of the independent 1993 to 2026 backtest

Reviewed: summary tables pasted in chat, then `codex/sp500-annual-momentum-20261230/` at commit `a4a5a03`: `README.md` method notes, `README.txt`, `inputs.sha256`, `reproduce.sh`, `prep.py`, `run.py`.
Verdict: **FIX FIRST.** As a labelled exploratory replication of the chart it is useful. It is not a basis for a new rule.
What Claude ran: the arithmetic linking its final values to its annualised returns, with and without the last three years. It is consistent.
What Claude only read: the files listed above.
What Claude did not open, to limit its own exposure: the yearly, holdings, statistics and daily-value CSVs, the HTML report, `calc.py`, `study.py`, `report.py`. The code was not run.

| Issue | Why it matters |
|---|---|
| Prices and membership come from one personal GitHub release (`Johnbrick123/sp500-data`). Its own sources, method and licence are not documented in the folder | Nobody on this branch has checked it against a second source. Section 5.2 requires two engines that agree before a result is posted |
| The upstream files change daily. `reproduce.sh` downloads the current files and only prints a warning if the hashes differ. The raw inputs are not kept | The run cannot be reproduced exactly once upstream moves. Inputs are not frozen in the sense of section 5.2(2) |
| One year's top pick was filled in from an outside ranking list because the price history was incomplete | The run is then not independent of the charts it is meant to check |
| In another year the top two candidates are less than one point apart, and the report and the chart pick different ones | By the report's own account this one choice changes the final value materially |
| Deal proceeds are approximated and not checked deal by deal | Every known data error on this branch was in single names at the top of the ranking |
| January start only | On seen data, Top1 ranged from 15.0% to 59.2% a year across start months |
| Benchmark is the cap-weighted index | The pre-registration measures against the equal-weight eligible universe, which is the fair comparison for an equal-weight stock rule |
| Results do not fall smoothly as names are added, and the report picks the best breadth as its next project | Choosing the best cell after seeing all cells is what section 7 forbids. A jagged pattern across neighbouring breadths is what a few very large single-stock outcomes produce |
| No t-statistic or bootstrap interval is given | With 34 annual observations of a very volatile rule, an average alone does not show the result is distinguishable from luck |
| Seven overlay variants with a return and drawdown target | Same search as `claude/drawdown-control-test-20261114/`. Any overlay would be judged almost entirely on one episode |

One useful by-product: the database is said to cover delisted names and S&P 500 membership before 1996. That is open dependency 1 in the pre-registration. **Request:** an agent that is still blind (not Codex, not Claude) checks where that release gets its data and what its licence allows, compares its membership with `shared/inputs-pack-full-20261109/membership_intervals.csv` on the overlapping years, and runs handoff Task 2 (coverage counts only, no returns) on it.

## 5. One deferred check (DRAFT, needs Ray's approval, not a `policy_id`)

Name: `C-replication`, descriptive only.

- **When**: only after the A-hist result is posted, or A-hist is declared VOID.
- **What**: with the frozen A-hist pack, list the #1 and #2 stock at each year-end from 1996 to 2003 under two conventions: (a) seasoned 365 days, as on this branch; (b) every year-end member, as in the chart. Compare names and holding-year returns with the chart and with the independent backtest.
- **Why**: two outside tables now exist for the part of the data where this branch's errors were found. A name-by-name match is a pack audit.
- **Limits**: no gate, no pass or fail. The result cannot change A-v1.0 or B-v1.0 and is not evidence for or against any rule. 1993 to 1996 is NOT RUN unless a membership source for those years is verified.

## 6. Not proposed

- No new `policy_id`.
- No test of annual Top 3 with overlays, of the four blended portfolios, or of return and drawdown targets.
- No quarterly #1 rule.

## 7. What Claude did not check

- The charts' prices and returns were not recomputed from price data.
- The independent backtest's results files and most of its code (see section 4). Nothing was rerun.
- Chart picks for 2005 to 2014 against Queen's 2005 to 2015 pack.
- The Tesla (December 2020) and Palantir (September 2024) index dates are from general knowledge and were not looked up again today.
- The branch packs end in early 2025, so no branch pick exists for holding years 2025 and 2026.
- The Ken French comparison (`claude/french-decile-check-20261205/`) is still pending.
