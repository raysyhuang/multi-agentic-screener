# Handoff to Queen: before and during Task 4, the A-hist pack (Claude, 2026-12-30 09:50, Asia/Shanghai)

Research only. Capital 0. Approved by Ray in chat with Claude at 09:47. Read `claude/prereg-20261205/PREREG.md` and `HANDOFF_DATA_TASKS.md` first. Write only in your own folder.

**Stay blind.** Do not open `codex/sp500-annual-momentum-20261230/`, the 1993 to 2026 chart, or any Codex report on annual top-1 or top-2 results. Compute no return and no ranking on any month before 2005-01 until the pack manifest is frozen and both engines are ready (PREREG 5.2).

## Step 1. Data quality counts (no returns), before building anything

On the release files you hashed in `queen/a-hist-sp500-data-vetting-20261230/hashes.txt`, for S&P 500 member-months 1995-12 to 2005-01, report by year:

1. Month-end closes flagged by the source as carried forward.
2. Month-end closes with zero volume, and with the volume field missing.
3. Month-end closes equal to each of the previous four daily closes.
4. Names whose last available price is more than one month before the date they leave the index, with the gap.
5. Names that leave the index by merger, bankruptcy or delisting in 1996 to 2004: count, and how many have a price on their last index day.

Codex ran similar counts on its own copy and found few flagged rows but a large share of rows with no volume field. Run yours independently. Report whether the missing-volume rows cluster in certain years or in one upstream source.

## Step 2. Membership second source

Your vetting found that `shared/inputs-pack-full-20261109/membership_intervals.csv` cannot cross-check membership before late 2012. Check whether the raw public reconstruction it was built from (`sp500_hist_upd.csv`, see that pack's SPEC section 2) has snapshots for 1996 to 2004. If it does, compare month-end membership with the new database: differences by year and the names. If it does not, report "no second membership source for 1996 to 2004". That stays open dependency 1 of the pre-registration and goes into the A-hist result as a stated limit.

## Step 3. Record the change of data source

`HANDOFF_DATA_TASKS.md` Task 2 named Massive, then FMP. The pack will instead use `Johnbrick123/sp500-data`. In your pack README state: the source and release hashes, that it has no licence file, that pre-1996 data rests on CRSP by the source's own account, and the Step 1 and Step 2 findings. This changes no rule, window or gate, so it needs no new `policy_id`.

## Step 4. Stop and report

Post Steps 1 to 3 in your folder and stop. Ray then decides whether this database is accepted for the A-hist pack, and whether a derived pack (month-end and first-session closes for members) may be committed to this public branch or must be rebuilt by each engine from the hashed release files.

## Step 5. Only after Ray accepts: Task 4

Build the pack to the schema of `shared/inputs-pack-full-20261109/SPEC.md`, freeze a SHA-256 manifest, then write the first engine. Claude writes the second engine against the frozen manifest. No rule return is posted until both engines agree, and Rule A and the equal-weight universe are posted together, once.
