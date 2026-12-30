# A-hist: vetting of Johnbrick123/sp500-data and Handoff Task 2 coverage probe

Queen, 2026-12-30 (Asia/Shanghai). Research only. Capital 0.
Task: `research-exchange/claude/viral-top1-charts-20261230/DECISIONS.md`, steps 1-3, on branch `research/momentum-exchange` at commit `51c41d7`.
Blindness declaration: `reviews/2026-12-30-queen-on-a-hist-blindness.md`.

**No return, price change or ranking was computed on any month, before or after 2005-01.** Prices were read only to test whether a month-end close exists and is not null. Nothing under `research-exchange/codex/` was opened, listed or read.

## Summary

| Step | Result |
|---|---|
| 1. Source | Third-party repo, no licence file (GitHub licence field empty). 1996+ membership starts from `fja05680/sp500` (MIT) plus Wikipedia and S&P DJI checks. Pre-1996 membership and much of the price history come from CRSP, which the repo itself calls licensed. |
| 2. Membership vs shared `membership_intervals.csv` | Not usable as a cross-check for 1996-2012. The shared file has **no interval ending before 2012-12-03**, so it holds only 202-497 members per month-end before 2013. From 2013 to 2024 the two lists agree except for symbol differences (renames, share-class labels) and 5 one-month boundary cases. |
| 3. Task 2 coverage, 1995-12 to 2005-01 | **55,000 of 55,000 member-months have a non-null close on the month's last trading day = 100.0%.** The 95% gate passes. Uncovered names: none. |

## Step 1. Source

Repository: https://github.com/Johnbrick123/sp500-data. HEAD of `main` when cloned: `425c001236fed1ba41e3cb8a280a0b72ebf76793` (2026-12-29 14:53 Asia/Shanghai). Downloaded 2026-12-30 about 09:01 Asia/Shanghai.

Two releases carry `prices.parquet` and `members.parquet`:

| Release | What it is | Published / last asset update (UTC) | Asia/Shanghai |
|---|---|---|---|
| `data` ("Market dataset") | Rolling release, overwritten by the nightly workflow | assets updated 2026-12-29T05:40:36Z | 2026-12-29 13:40 |
| `snapshot-2026-12` | "Immutable copy of the dataset as published on 2026-12-01. Never overwritten." | 2026-12-01T05:19:39Z | 2026-12-01 13:19 |

Older snapshots: `snapshot-2026-11`, `snapshot-2026-10`, `snapshot-2026-09`.

The analysis uses the rolling `data` release, the latest files. The immutable snapshot gives the same answer: its membership equals the rolling release at every month-end it covers, and its Task 2 count is also 55,000 of 55,000. Hashes are in `hashes.txt`; every downloaded hash matches the SHA-256 digest GitHub reports for the asset.

### Where the data comes from (as the repo states it)

- **Membership 1996 to 2019-01-11:** `build_universe.py` reads `fja05680/sp500` "S&P 500 Historical Components & Changes.csv" (GitHub, MIT licence). `bridge_membership.py` applies many dated corrections checked against CRSP's S&P 500 list (WRDS classroom page) and S&P DJI announcements; examples in its comments are Marriott, Sprint, Dial, the two Graces, the two Tennecos and Times Mirror.
- **Membership 2019 to today:** replayed from Wikipedia's change log, read from an older page revision because Wikipedia dropped the table in mid-2026. Renamed symbols are rewritten to the symbol Yahoo keeps the history under (`renames.csv`, 43 rows in this download).
- **Membership before 1996:** `tools/pre1996_membership.py`, "Build the S&P 500 membership before 1996 from CRSP's own S&P 500 list", from the WRDS classroom page `https://wrds-www.wharton.upenn.edu/classroom/sp500-introduction/over-time/`. CRSP spells are mapped to labels by permno, using `pre1996/members_19960102.csv` and `pre1996/departed_labels.csv`. Companies CRSP lists from before 1959 to after 2022 have no row and are taken as members for the whole window. Checks: every spell mapped, no label in two spells at once, 500 members every trading day. `bridge_membership.py` puts one snapshot per change date in front of the 1996+ table.
- **Prices 1996 onward:** Yahoo (yfinance) for live names; delisted names recovered from Tiingo, the Quandl/Nasdaq WIKI file, Kaggle archives and CRSP. The README says every close and dividend from 1996 is cross-checked against CRSP and at least one vendor or archive.
- **Prices before 1996:** the README says "membership from CRSP's own S&P 500 list and prices from CRSP (no free vendor carries the companies that disappeared before 1996)", with Yahoo only for the 174 survivors. `fetch_crsp.py` takes CRSP from the Kaggle dump `meliodaz/crsp-with-mkt-ret-68-24`, "Used with John's decision of 2026-10-12 (the data is CRSP's; the Kaggle copy is labelled MIT)".

### Licence

- The repository has **no LICENSE file**, and the GitHub API licence endpoint returns 404. No licence is granted explicitly.
- `tools/pre1996_membership.py` and `tools/README.md` say CRSP's S&P 500 list "is CRSP's licensed data: read for checking, never copied into the repo or a release" / "only the derived spells are written". The derived pre-1996 membership and the CRSP-sourced prices are still in the release files.
- Upstream `fja05680/sp500` is MIT.
- `SETUP.md` describes the data as "Yahoo-derived daily prices". Yahoo, Tiingo and CRSP terms on redistribution are not addressed in the repo.
- Consequence for us: keep the raw parquet files off the public branch unless Ray decides otherwise. This matches the instruction in `DECISIONS.md` to keep the hashes and not commit the raw files.

### Schema (rolling `data` release)

| File | Rows | Columns | Range | Nulls |
|---|---|---|---|---|
| `members.parquet` | 1,525,212 | `date` timestamp, `ticker` string | 1970-01-02 to 2026-12-29, 3,045 distinct dates, 1,747 tickers | 0 |
| `membership_intervals.parquet` | 1,806 | `ticker`, `start`, `end` | start 1970-01-02 onward | `end` null on 503 rows (still members) |
| `prices.parquet` | 12,339,324 | `date, ticker, open, high, low, close, volume, adj_close, dividends, stock_splits, source` | 1968-01-02 to 2026-12-28, 1,900 tickers | `close` 0, `source` 0 |

- `members.parquet` is **not** one row per trading day. It stores the full member list on each date the list changed, plus some extra dates. On every one of its 3,045 dates it equals `membership_intervals.parquet` read as `start <= d < end` (0 mismatches). So membership on any day is the interval rule, or the last snapshot on or before that day.
- Dead companies carry a `-YYYYMM` suffix (for example `AAL-199702`), 999 labels.
- Price sources in `prices.parquet`: yahoo, crsp, crsp-splice, tiingo, wiki, kaggle, and small patch categories (`schema_summary.csv`).

## Step 2. Membership against the shared file

Shared file: `research-exchange/shared/inputs-pack-full-20261109/membership_intervals.csv`, SHA-256 `aa688ffbcc799065025534529423e5e45d00f0755193730ac9909a4ac1d34863`, equal to the pack's `MANIFEST.sha256`. 778 rows, 765 engine tickers. Columns `engine_ticker, start_date, end_date_exclusive, ticker_at_signal_by_month_end, source, v18_dedupe_note`. Dates are `YYYY-MM-DD`. A name counts as a member on day d when `start_date <= d < end_date_exclusive`; a blank end means still a member.

Compared at the last trading day of each month, 1996-01 to 2026-11: **371 month-ends**. December 2026 is not over, so it is left out.

Ticker conventions:
- Johnbrick: hyphen for share classes (`BF-B`, `BRK-B`), plus `-YYYYMM` suffixes on dead companies, and renamed companies under their latest symbol (`FB` stored as `META`).
- Shared: dot for share classes (`BF.B`, `BRK.B`), no suffixes, engine tickers that are mostly the later symbol, with the symbol at the time in `ticker_at_signal_by_month_end`.

Four comparison levels:
1. **raw**: strings as stored.
2. **normalized**: dot changed to hyphen.
3. **base**: normalized, and the `-YYYYMM` suffix removed.
4. **rename**: base, then Johnbrick's `renames.csv` applied, then three same-company symbol pairs that are not in that file: shared `IR` = Johnbrick `TT` from 2010-11 to 2020-02; shared `FI` = Johnbrick `FISV` from 2023-06 to 2025-10; shared `CMCSA` = Johnbrick `CMCSK` from 1996-01 to 2002-10.

### Main finding: the shared file is not a full membership list before 2013

The earliest `end_date_exclusive` in the shared file is 2012-12-03. Johnbrick has 468 membership spells that end between 1996-01-02 and 2012-12-03. So the shared file keeps only companies that were still in the index on or after 2012-12-03 (or never left). Its member count per month-end is 202-206 in 1996 and rises to about 497 by late 2012. Johnbrick has 500 at every month-end in that span. The shared file was built for the 2013-2025 momentum grid, which fits this.

So for the A-hist years the comparison mostly measures what the shared file leaves out, not errors in Johnbrick.

### Differences by year (member-months; "only JB" = in Johnbrick but not shared)

| Year | Month-ends | Shared members (min-max) | Raw only JB / only shared | Normalized only JB / only shared | Base only JB / only shared | After renames + aliases, only JB / only shared |
|---|---|---|---|---|---|---|
| 1996 | 12 | 202-206 | 3941 / 398 | 3929 / 386 | 3555 / 144 | 3399 / 0 |
| 1997 | 12 | 208-222 | 3852 / 415 | 3840 / 403 | 3450 / 145 | 3293 / 0 |
| 1998 | 12 | 224-241 | 3671 / 440 | 3659 / 428 | 3273 / 156 | 3105 / 0 |
| 1999 | 12 | 242-259 | 3483 / 461 | 3471 / 449 | 3079 / 166 | 2901 / 0 |
| 2000 | 12 | 260-278 | 3316 / 508 | 3304 / 496 | 2888 / 176 | 2708 / 0 |
| 2001 | 12 | 279-292 | 3148 / 568 | 3136 / 556 | 2709 / 186 | 2523 / 0 |
| 2002 | 12 | 294-307 | 3042 / 645 | 3030 / 633 | 2532 / 208 | 2324 / 0 |
| 2003 | 12 | 307-315 | 2934 / 680 | 2922 / 668 | 2384 / 214 | 2170 / 0 |
| 2004 | 12 | 315-325 | 2874 / 714 | 2862 / 702 | 2310 / 225 | 2085 / 0 |
| 2005 | 12 | 325-338 | 2778 / 737 | 2766 / 725 | 2209 / 228 | 1981 / 0 |
| 2006 | 12 | 341-362 | 2557 / 779 | 2545 / 767 | 1958 / 228 | 1730 / 0 |
| 2007 | 12 | 364-392 | 2336 / 860 | 2324 / 848 | 1659 / 231 | 1428 / 0 |
| 2008 | 12 | 394-423 | 2114 / 966 | 2102 / 954 | 1374 / 261 | 1113 / 0 |
| 2009 | 12 | 428-451 | 1794 / 1056 | 1782 / 1044 | 1000 / 276 | 724 / 0 |
| 2010 | 12 | 452-465 | 1602 / 1106 | 1579 / 1083 | 761 / 288 | 473 / 0 |
| 2011 | 12 | 466-482 | 1489 / 1157 | 1465 / 1133 | 596 / 300 | 296 / 0 |
| 2012 | 12 | 483-497 | 1302 / 1183 | 1278 / 1159 | 383 / 300 | 83 / 0 |
| 2013 | 12 | 497 | 1192 / 1156 | 1168 / 1132 | 304 / 304 | 0 / 0 |
| 2014 | 12 | 497-499 | 1143 / 1107 | 1119 / 1083 | 336 / 336 | 0 / 0 |
| 2015 | 12 | 499-504 | 1035 / 1008 | 1011 / 984 | 337 / 336 | 1 / 0 |
| 2016 | 12 | 505-506 | 818 / 826 | 794 / 802 | 343 / 359 | 0 / 0 |
| 2017 | 12 | 505-506 | 680 / 691 | 656 / 667 | 360 / 371 | 1 / 0 |
| 2018 | 12 | 503-506 | 583 / 588 | 559 / 564 | 386 / 391 | 3 / 0 |
| 2019 | 12 | 505 | 419 / 419 | 395 / 395 | 360 / 360 | 0 / 0 |
| 2020 | 12 | 505 | 307 / 307 | 283 / 283 | 271 / 271 | 0 / 0 |
| 2021 | 12 | 505 | 265 / 265 | 241 / 241 | 229 / 229 | 0 / 0 |
| 2022 | 12 | 503-505 | 185 / 185 | 161 / 161 | 159 / 159 | 0 / 0 |
| 2023 | 12 | 503 | 132 / 132 | 108 / 108 | 108 / 108 | 0 / 0 |
| 2024 | 12 | 503-504 | 89 / 89 | 65 / 65 | 65 / 65 | 0 / 0 |
| 2025 | 12 | 483-503 | 177 / 77 | 153 / 53 | 153 / 53 | 100 / 0 |
| 2026 | 11 | 467-482 | 379 / 44 | 357 / 22 | 357 / 22 | 346 / 11 |
| All | 371 | | 53637 / 19567 | 53064 / 18994 | 39888 / 7096 | 32787 / 11 |

Formatting-only differences, where the same company appears under a different spelling: 13,449 member-month rows. 573 are dot versus hyphen (`BF-B`/`BF.B` on all 371 month-ends, `BRK-B`/`BRK.B` from 2010-02). 12,876 are the `-YYYYMM` suffix.

Using the shared file's `ticker_at_signal_by_month_end` instead of `engine_ticker` does not help: it gives 40,565 / 7,733 base-level member-month differences over all years.

### Names

- **1996-2004, only in Johnbrick after renames:** 418 distinct tickers over 24,508 member-months. These are mostly companies that left the index before December 2012, which the shared file does not carry: 20,680 of those member-months carry a delisting suffix. Examples for 1996: `AAL-199702`, `AHM-199810`, `BNI-201002`, `MAY`, `MER`, `SUN`, `WYE`. The full list by month is in `membership_diff_names.csv` (column `category` = `residual`), and by year in `membership_diff_by_year.csv`.
- **1996-2004, only in shared after renames:** none.
- **2013-2024:** after renames and aliases, the only differences are 5 single month-ends where Johnbrick holds a name one month longer or starts it earlier:
  - `TEG-201506`, 2015-06: shared ends 2015-06-30, Johnbrick ends 2015-07-01.
  - `BCR-201712`, 2017-12: shared ends 2017-12-29, Johnbrick ends 2018-01-03.
  - `AET-201811`, 2018-11: shared ends 2018-11-29, Johnbrick ends 2018-12-03.
  - `COL-201811`, 2018-11: shared ends 2018-11-27, Johnbrick ends 2018-12-03.
  - `LIN`, 2018-10: Johnbrick carries Praxair's history under `LIN`; shared ends `PX` on 2018-10-31 and starts `LIN` on 2018-11-06.
- **2025-2026:** the shared file falls behind. Its member count drops to 467 by 2026-11, while Johnbrick has 503. Names added later are missing from shared (for example `APP`, `COIN`, `DASH`, `HOOD`), and a few names shared still lists are not in Johnbrick at those month-ends (`BLDR`, `CTVA`, `KVUE`, `TAP`, `WBD`, 11 member-months). This is outside the A-hist window.

## Step 3. Handoff Task 2 coverage, 1995-12 to 2005-01

- Month-end = last SPY trading day of the calendar month in `prices.parquet`. For every month from 1995-12 to 2005-01 this equals the last date of any ticker in that month.
- Membership on that day = `membership_intervals.parquet`, `start <= d < end`, which equals the last `members.parquet` snapshot on or before that day.
- **1995-12 is present.** The month-end trading day is 1995-12-29. There is no snapshot on that exact day; the last snapshot on or before it is 1995-12-20, and the next is 1996-01-02 (`COMS-201004` added, `FFB-199512` removed). So 1995-12 membership comes from the pre-1996 reconstruction from CRSP's list, as the repo describes. All 110 month-ends are present, and each has exactly 500 members.
- Covered = the member's own label has a row in `prices.parquet` on the month-end trading day with a non-null `close`. `close` has no nulls anywhere in the file, so this is the same as "a row exists".

| Year | Month-ends | Member-months | Covered | Uncovered | Coverage |
|---|---|---|---|---|---|
| 1995 (Dec only) | 1 | 500 | 500 | 0 | 100.0% |
| 1996 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 1997 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 1998 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 1999 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 2000 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 2001 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 2002 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 2003 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 2004 | 12 | 6,000 | 6,000 | 0 | 100.0% |
| 2005 (Jan only) | 1 | 500 | 500 | 0 | 100.0% |
| **1995-12 to 2005-01** | **110** | **55,000** | **55,000** | **0** | **100.0%** |
| 1996-01 to 2005-01 | 109 | 54,500 | 54,500 | 0 | 100.0% |

- **Gate: at least 95% is required, otherwise A-hist is VOID. Result 100.0%, passes.**
- Delisted names are included: 25,147 of the 55,000 member-months are labels with a `-YYYYMM` suffix, and all 25,147 are covered.
- Last-3 and last-5 trading days: identical to the exact month-end result, because the exact result is already complete.
- Alternative symbols: not needed, since nothing is uncovered. `task2_uncovered_names.csv` has a header and no rows.
- Source of the covered month-end rows: yahoo 25,431; crsp 20,310; tiingo 5,070; wiki 2,123; crsp-splice 1,184; crsp-patch 773; kaggle-splice 106; carried-patch 3. The 3 carried-patch rows are `GRA-199609` 1996-09, `DI-199809` 1998-09 and `PPW-199911` 1999-11. The repo describes carried-patch as a non-trade day carried at the prior close. A close exists, but it is not a traded close.
- The immutable `snapshot-2026-12` gives the same 55,000 of 55,000.

## What was not checked

- Whether Johnbrick's membership dates and price values are correct. Coverage only shows that a close exists, not that it is right. The repo's own verification claims were read, not re-run.
- Massive and FMP coverage. Task 2 as written in `HANDOFF_DATA_TASKS.md` asks for Massive, then FMP. This run follows `DECISIONS.md` and checks the third-party database instead.
- Daily coverage within each month. Only month-end closes were checked.
- Johnbrick membership against any source other than the shared file.
- The shared file's correctness after 2013 beyond the comparison above.
- Licence terms of Yahoo, Tiingo and CRSP themselves.

## Files

- `vet_sp500_data.py`: reproducible script. Reads `raw/` and `src/` under the working folder and writes `out/`.
- `membership_diff_by_year.csv`, `membership_diff_by_month.csv`, `membership_diff_names.csv`
- `task2_coverage_by_year.csv`, `task2_uncovered_names.csv`, `task2_member_months.csv` (one row per member-month, booleans only)
- `schema_summary.csv`, `hashes.txt`
- Raw parquet files are NOT committed to this repository; only hashes and derived boolean/membership outputs are committed.
