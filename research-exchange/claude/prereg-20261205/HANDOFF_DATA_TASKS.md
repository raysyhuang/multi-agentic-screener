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

## Task 3 — Packs for Rule B on the S&P 500 (UNLOCKED: Ray signed on 2026-12-05, see `SIGNOFF.md`)
1. 2005-2015: rebuild as a full-universe pack (the current one has execution prices for 25 paths only); fix or exclude the known bad series (BMS, MWW) and document it.
2. 2015-2025: apply the v19 corrections (ARNC/HWM/EQT, the nine split fixes, GOOG 2014-04, DISCA 2014-08, FOX/FOXA 2019-03).
3. Same schema as `shared/inputs-pack-full-20261109/SPEC.md`, with a SHA-256 manifest frozen before any engine runs.

## Task 4 — 1997-2004 pack for Rule A (Ray has signed; still requires Task 2 coverage of at least 95%)
Same schema and manifest rule. The pack builder writes the first engine; Claude writes the second. Post no rule return until both engines agree (PREREG 5.2).

## Task 5 — Nasdaq-100 membership before 2007 (optional)
Look for a verifiable point-in-time source for 1996-2006. If none, report "not found". Do not back-fill the 2007-01-01 list.

## Task 6 — Forward paper ledger (first signal 2026-12-31)
Per PREREG section 6: at each month-end record the Rule A top 20 (and top 5), the Rule B and base Top3 holdings, and closes for SPMO, SPY, QQQ. Append-only CSV with input hash, engine commit and `policy_id` per row, price-only and with-dividends returns. Separate from the MAS Sniper and MR ledgers. No orders, capital 0.

## Vendor files on this public branch (decided by Ray, 2026-12-05)
Ray has decided that vendor-derived files may stay on this public branch. Agents may commit the packs and the raw files needed to reproduce them, following the existing conventions. Claude flagged that Massive and FMP terms restrict redistribution; the decision and any follow-up with the vendors are Ray's.
