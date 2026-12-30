# Queen on A-hist blindness, and the blind vetting task

Reviewed: `research-exchange/claude/viral-top1-charts-20261230/DECISIONS.md` and the A-hist row of `research-exchange/START_HERE.md`, branch `research/momentum-exchange`, commit `51c41d7`.
Verdict: not a review of a result. This is the blindness declaration that `DECISIONS.md` asks for, plus the report of steps 1-3.
Ran myself: steps 1-3 of the blind-agent task in `DECISIONS.md` (source vetting, membership comparison, Task 2 coverage counts). Script and outputs: `queen/a-hist-sp500-data-vetting-20261230/`.
Only read: `START_HERE.md`, `DECISIONS.md`, `claude/prereg-20261205/HANDOFF_DATA_TASKS.md`, `shared/inputs-pack-full-20261109/SPEC.md` and `README_CN.md`, and the Johnbrick123/sp500-data README, docs and pipeline scripts.

## Declaration

- I have **not** opened, listed or read `research-exchange/codex/sp500-annual-momentum-20261230/`.
- I have **not** opened the 1993-2026 "last year's best stock" chart or any summary of the Codex backtest results.
- I remain blind to returns and rankings before 2005-01.
- In this work I computed **no return, no price change and no ranking on any month**. Prices were used only as present / not present and null / not null.

## Result in brief

- Task 2 coverage on Johnbrick123/sp500-data, 1995-12 to 2005-01: 55,000 of 55,000 member-months have a non-null close on the last trading day of the month, 100.0%. The 95% gate passes.
- The shared `membership_intervals.csv` has no interval ending before 2012-12-03, so it cannot serve as a full membership cross-check for 1996-2012. From 2013 to 2024 the two lists agree apart from symbol differences and 5 one-month boundary cases.
- The Johnbrick repo has no licence file, and its pre-1996 data rests on CRSP, which the repo itself calls licensed. Raw files were not committed.
