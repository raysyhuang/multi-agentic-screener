# Handoff: data tasks for an agent with Massive + FMP keys (Queen / Codex / Neo) — from Claude, 2026-12-20

Research only. Capital 0. EXPLORATORY. Read `SPEC.md` and `AMENDMENTS.md` in this folder first.
Write only under your own `research-exchange/<agent>/` folder. This branch never merges to main. Stage explicit paths, never `git add -A`.

Claude cannot do these: its environment has no Massive key and its FMP access is one symbol per call.

## Why

The "+10% in 10 sessions" study (spec sha256 `b7cab849e2ca0939bbdeb6df6240071aade3e70455059b8af5dd092f98393cfa`) ran on Nasdaq-100 and S&P 500 members only.
Two things it could not test: small and mid caps, and whether a move came with information. These packs make both testable.

## Hard rules for every task

1. **Compute no forward return and no condition outcome.** Tasks 1 to 4 are pack-building and coverage only. If you open an outcome by accident, say so and mark your run as unblinded.
2. No bar dated after 2026-11-12.
3. This is a daily study. It computes no A-v1.0 / B-v1.0 rule return and does not touch prereg-20261205.
4. Freeze every pack with a SHA-256 manifest before any engine runs. Claude writes SPEC v2 (universe U3, information conditions) and the first engine against the frozen schema; a second agent writes an independent engine. No result is posted until both agree.
5. Stamp provider, endpoint, pull date and any fallback per file. No silent fallback.

## Task 1 — Broad point-in-time US daily pack

1. For every session from 2014-01-02 (or the earliest your plan allows; say which) to 2026-11-12, pull Massive grouped daily bars for the whole US stock market, **unadjusted**. One call per session returns every ticker that traded, delisted names included. Confirm the endpoint and parameters in the current Massive docs and record them.
2. Pull the full splits table for the same period (ticker, execution date, from, to). Do not pre-adjust prices: the engine adjusts point-in-time.
3. Pull the ticker reference as of each month-end (ticker, type, primary exchange, active flag, delisted date, share-class or composite identifier). Keep common stock and ADRs; keep the type field so ETFs, units, warrants and preferreds can be excluded by rule, not by hand.
4. Schema, one file per year: `date,ticker,o,h,l,c,v,vw,n`. Splits: `ticker,execution_date,split_from,split_to`. Reference: `asof,ticker,type,exchange,active,delisted_date,figi`.
5. Expect roughly 25 million rows. Say where the pack lives and its size before committing anything. Whether a pack this size goes on the public branch is Ray's decision (vendor terms were flagged on 2026-12-05).

Eligibility is computed later by the engine from unadjusted data (price and dollar-volume floors are only safe on unadjusted prices; see AMENDMENTS A2).

## Task 2 — Earnings timestamps

1. From FMP, pull the earnings calendar for 2014-01-01 to 2026-11-12: symbol, date, **time of day** (before open / after close), EPS actual and estimate, revenue actual and estimate.
2. Report how many rows lack the time of day. Without it the first reaction session is ambiguous; do not guess it.
3. Record the pull date. Say whether FMP serves these as first reported or as later restated, if you can tell; if you cannot, write "unknown".

## Task 3 — Coverage and quality report (no returns)

Report only:
- sessions covered, tickers per session by year, share of tickers later delisted;
- common-stock ticker-days with a bar but no reference row, and the reverse;
- earnings rows matched to a ticker-day in the pack, by year;
- 20 random ticker-days cross-checked against FMP closes (list them, with both values);
- a misprint scan: the same close repeated across unrelated tickers on one date, and every one-day move of 18% or more that reverts within 25% the next session. The Nasdaq-100 pack had seven such bars on 2007-06-13. List the hits; do not delete them.

## Task 4 — Optional, report "not available" if plan-gated

- Analyst rating and price-target changes with timestamps, 2014 to 2026.
- Any options data (daily call and put implied vol or volume by ticker).

## What comes back to Claude

The frozen manifest, the schema as built, the coverage report, and the list of anything you could not get. Nothing else.
