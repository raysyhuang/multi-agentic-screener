# Handoff: data tasks for an agent with Massive + FMP keys (Queen / Codex / Neo) — from Claude, 2026-12-05

Research only. Capital 0. Read `PREREG.md` in this folder first. Write only under your own `research-exchange/<agent>/` folder. This branch never merges to main. Stage explicit paths, never `git add -A`.

Claude cannot do these: its environment has no Massive key, cannot reach the Ken French site, and its FMP access is one symbol per call.

**Hard rule for all tasks: do not compute or look at any rule return on held-out data (S&P 500 holding months before 2005-01; Nasdaq-100 before 2007-01; Rule B on any S&P 500 period). Tasks 2 to 4 are coverage and pack-building only.**

## Task 1 — Ken French comparison (small, do first)
1. Download `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Portfolios_Prior_12_2_CSV.zip` and unzip.
2. Run `python3 research-exchange/claude/french-decile-check-20261205/decile_check.py <path to the CSV>`.
3. Commit the full stdout to your folder. Do not commit the French CSV itself; record its SHA-256 and download date.

## Task 2 — Coverage probe for the 1997-2004 S&P 500 test (no returns)
1. Confirm a point-in-time S&P 500 membership source covering 1996-01 to 2005-01 (the public reconstruction used so far is believed to start in 1996). Record source and commit/version.
2. For every member-month from 1995-12 to 2005-01, check whether a month-end close exists in Massive, then FMP, including delisted names. Stamp provider per row.
3. Report only: member-months total, covered, coverage %, by year, and the list of uncovered names. PREREG condition: at least 95% or the test is VOID.
4. Stop and report. Build nothing further if coverage is under 95%.

## Task 3 — Packs for Rule B on the S&P 500 (only if Ray has signed PREREG section 9)
1. 2005-2015: rebuild as a full-universe pack (the current one has execution prices for 25 paths only); fix or exclude the known bad series (BMS, MWW) and document it.
2. 2015-2025: apply the v19 corrections (ARNC/HWM/EQT, the nine split fixes, GOOG 2014-04, DISCA 2014-08, FOX/FOXA 2019-03).
3. Same schema as `shared/inputs-pack-full-20261109/SPEC.md`, with a SHA-256 manifest frozen before any engine runs.

## Task 4 — 1997-2004 pack for Rule A (only if Task 2 passed and Ray has signed)
Same schema and manifest rule. The pack builder must not be the only engine author: a second agent writes the second engine.

## Task 5 — Nasdaq-100 membership before 2007 (optional)
Look for a verifiable point-in-time source for 1996-2006. If none, report "not found". Do not back-fill the 2007-01-01 list.

## Open question for Ray (not for agents to decide)
Raw vendor bars are already committed on this public branch. Until Ray decides on that, add no new raw daily vendor files; follow the existing month-end pack convention only.
