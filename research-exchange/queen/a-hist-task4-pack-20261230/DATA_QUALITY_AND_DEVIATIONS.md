# A-hist Task 4: data quality and deviations from the data plan (Queen, 2026-12-30, Asia/Shanghai)

Research only. Capital 0. No rule return, benchmark return, ranking or pick appears in this file.

Inputs, SHA-256 verified: `prices.parquet` `b99e82ba…8d789c`, `members.parquet` `d9b34856…0ef3`, `membership_intervals.parquet` `a68fc799…998b` (Johnbrick123/sp500-data, rolling `data` release).

## 1. Four data-quality counts, 1995-12 to 2005-01

Definitions:
- Member on a day: `start <= day` and (`end > day` or `end` null) in `membership_intervals.parquet`.
- Flat close streak "ending" at a row: number of consecutive sessions of that ticker, ending at that row, with the same `close` (1 = different from the prior session). "Covering": length of the whole identical-close run that contains the row.
- Missing volume includes the 8 daily member-days that have no price row at all.

### Month-end member-months (55,000 over 110 month-ends)

| year | rows | flat>=3 ending | flat>=5 ending | flat>=10 ending | flat>=5 covering | zero volume | missing volume | carried-patch |
|---|---|---|---|---|---|---|---|---|
| all | 55000 | 200 | 9 | 0 | 32 | 14 | 21497 | 3 |
| 1995 | 500 | 10 | 0 | 0 | 2 | 1 | 274 | 0 |
| 1996 | 6000 | 112 | 7 | 0 | 21 | 11 | 3161 | 1 |
| 1997 | 6000 | 34 | 1 | 0 | 7 | 0 | 3028 | 0 |
| 1998 | 6000 | 7 | 1 | 0 | 2 | 1 | 2777 | 1 |
| 1999 | 6000 | 14 | 0 | 0 | 0 | 1 | 2525 | 1 |
| 2000 | 6000 | 10 | 0 | 0 | 0 | 0 | 2305 | 0 |
| 2001 | 6000 | 1 | 0 | 0 | 0 | 0 | 2018 | 0 |
| 2002 | 6000 | 2 | 0 | 0 | 0 | 0 | 1847 | 0 |
| 2003 | 6000 | 9 | 0 | 0 | 0 | 0 | 1747 | 0 |
| 2004 | 6000 | 1 | 0 | 0 | 0 | 0 | 1679 | 0 |
| 2005 | 500 | 0 | 0 | 0 | 0 | 0 | 136 | 0 |

By source (month-end):

| source | rows | flat>=3 ending | flat>=5 ending | flat>=5 covering | zero volume | missing volume | carried-patch |
|---|---|---|---|---|---|---|---|
| crsp | 20310 | 104 | 2 | 17 | 0 | 20310 | 0 |
| crsp-splice | 1184 | 8 | 0 | 0 | 0 | 1184 | 0 |
| crsp-patch | 773 | 0 | 0 | 0 | 0 | 3 | 0 |
| yahoo | 25431 | 72 | 6 | 12 | 0 | 0 | 0 |
| tiingo | 5070 | 13 | 1 | 3 | 0 | 0 | 0 |
| wiki | 2123 | 3 | 0 | 0 | 11 | 0 | 0 |
| kaggle-splice | 106 | 0 | 0 | 0 | 0 | 0 | 0 |
| carried-patch | 3 | 0 | 0 | 0 | 3 | 0 | 3 |

Overlaps (month-end): flat>=5 ending and zero volume 0; flat>=5 ending and missing volume 2; flat>=5 ending and carried-patch 0; zero volume and carried-patch 3; missing volume and carried-patch 0. Rows with flat>=5 ending, zero volume or carried-patch: 23.

### Daily member-days (1,153,500 over 2,307 sessions)

| year | rows | flat>=3 ending | flat>=5 ending | flat>=10 ending | flat>=5 covering | flat>=10 covering | zero volume | missing volume | carried-patch |
|---|---|---|---|---|---|---|---|---|---|
| all | 1153500 | 4321 | 162 | 0 | 668 | 6 | 273 | 452170 | 29 |
| 1995 | 10000 | 142 | 2 | 0 | 14 | 0 | 20 | 5512 | 0 |
| 1996 | 127000 | 2176 | 113 | 0 | 457 | 0 | 212 | 66986 | 1 |
| 1997 | 126500 | 973 | 37 | 0 | 149 | 6 | 15 | 63978 | 8 |
| 1998 | 126000 | 296 | 5 | 0 | 21 | 0 | 4 | 58482 | 3 |
| 1999 | 126000 | 302 | 0 | 0 | 2 | 0 | 2 | 53180 | 2 |
| 2000 | 126000 | 285 | 4 | 0 | 20 | 0 | 10 | 48548 | 9 |
| 2001 | 124000 | 51 | 1 | 0 | 5 | 0 | 5 | 41823 | 4 |
| 2002 | 126000 | 23 | 0 | 0 | 0 | 0 | 1 | 38924 | 1 |
| 2003 | 126000 | 39 | 0 | 0 | 0 | 0 | 4 | 36718 | 1 |
| 2004 | 126000 | 32 | 0 | 0 | 0 | 0 | 0 | 35298 | 0 |
| 2005 | 10000 | 2 | 0 | 0 | 0 | 0 | 0 | 2721 | 0 |

By source (daily): crsp 427,249 rows, all with missing volume, 102 flat>=5 ending; crsp-splice 24,844, all missing volume; yahoo 534,674, 32 flat>=5 ending, 3 zero volume; tiingo 107,249, 19 flat>=5 ending, 1 zero volume; wiki 44,504, 229 zero volume; crsp-patch 12,696, 69 missing volume, 11 zero volume; carried-patch 29, all zero volume; kaggle-splice 2,247; no price row 8.

Overlaps (daily): flat>=5 ending and zero volume 1; flat>=5 ending and missing volume 110; flat>=5 ending and carried-patch 1; zero volume and carried-patch 29; flat>=5 covering and carried-patch 4. Rows with flat>=5 ending, zero volume or carried-patch: 434.

The 8 daily member-days with no price row are the last member days of names whose series ends shortly before the index removal: TWX-200101 2001-01-12, AGC-200108 2001-08-29, RAL-200112 2001-12-13, IMNX-200207 2002-07-16, COC-B-200208 2002-09-03, RATL-200302 2003-02-21, MIR-201012 2003-07-15 and 2003-07-16.

### Execution dates (first session after each signal month-end, signals 1996-12 to 2004-12, eligible names)

| year | rows | flat>=3 ending | flat>=5 ending | flat>=5 covering | zero volume | missing volume | carried-patch | missing close |
|---|---|---|---|---|---|---|---|---|
| all | 45543 | 85 | 4 | 11 | 5 | 16969 | 4 | 29 |
| 1997 | 5701 | 38 | 3 | 10 | 3 | 2900 | 2 | 2 |
| 1998 | 5620 | 12 | 1 | 1 | 0 | 2642 | 0 | 4 |
| 1999 | 5534 | 17 | 0 | 0 | 0 | 2341 | 0 | 8 |
| 2000 | 5457 | 9 | 0 | 2 | 2 | 2058 | 2 | 4 |
| 2001 | 5428 | 3 | 0 | 0 | 0 | 1801 | 0 | 3 |
| 2002 | 5652 | 2 | 0 | 0 | 0 | 1749 | 0 | 2 |
| 2003 | 5798 | 1 | 0 | 0 | 0 | 1705 | 0 | 0 |
| 2004 | 5872 | 3 | 0 | 0 | 0 | 1645 | 0 | 6 |
| 2005 | 481 | 0 | 0 | 0 | 0 | 128 | 0 | 0 |

Execution coverage: 45,514 of 45,543 eligible execution rows have a close. The other 29 have no close because the name's price series ends on or before the signal date (28 left the index before the execution date; COC-B-200208 was still a member on 2002-09-03 but its series ends 2002-08-30). All 29 are documented cash-outs: if such a name is selected, its slot stays in cash (SPEC_AHIST section 8). Across all members (eligible or not) the count is 30 missing, the extra one being PVT-199906, not eligible. The 4 carried-patch execution rows are all eligible: PAC-199703, MD-199707, RNB-199912, USW-200006.

### Takeaways

- Missing volume is concentrated in CRSP-derived rows: every `crsp` and `crsp-splice` row has no volume, because the CRSP dump used by the source has no volume field. It does not mean the stock did not trade. Missing-volume share falls over time as more series come from Yahoo.
- Carried-patch rows (no trade, prior close carried) are rare: 3 month-end rows and 29 daily rows, all with zero volume.
- Zero-volume rows are mostly `wiki` (229 daily) and carried-patch (29 daily).
- Flat closes are concentrated in 1996-1997 and mostly in CRSP rows. No month-end row ends a streak of 10 or more identical closes; 6 daily rows sit inside a run of 10 or more.
- Flat closes, zero volume and carried-patch are flags only. No row was removed or changed because of them.

## 2. Deviations from the original data plan

`claude/prereg-20261205/HANDOFF_DATA_TASKS.md` Task 2 named Massive, then FMP. The A-hist pack instead uses `Johnbrick123/sp500-data`. This changes no rule, window or gate, so no new `policy_id`.

1. Source: rolling `data` release of `Johnbrick123/sp500-data`, pinned by the SHA-256 values above. The earlier vetting found it identical to `snapshot-2026-12` on 1995-12 to 2005-01.
2. Licence: the repository has no LICENSE file.
3. CRSP boundary: by the source's own account, membership before 1996 and much of the delisted price history come from CRSP, which is licensed data. The raw parquet files are not committed to this public branch. Reproducibility is through `build_ahist_pack.py` plus the pinned input hashes, run by anyone holding the same release files. `spinoffs.csv` comes from the same repository's git history.
4. Second membership source for 1996-2012: `shared/inputs-pack-full-20261109/membership_intervals.csv` has no interval ending before 2012-12-03, so it cannot check this window. The raw public reconstruction behind it, `sp500_hist_upd.csv` (SHA-256 `36326709d46d6cd25834de5df457b16f5f96fad3a06b9beac28f7b88aa0b0d54`), does have snapshots from 1996-01-02. A first comparison at the 108 month-ends 1996-01 to 2004-12 found that file lists 487 to 495 names per snapshot against 500 in Johnbrick123. After aligning known label differences, every name in `sp500_hist_upd.csv` was found in Johnbrick123, and the remaining differences are names present only in Johnbrick123 (about 5 to 14 per month). The source repo notes that the upstream file's single "S" stood for both Sears and Sprint. So this second source is incomplete rather than contradictory, and it is not an independent check of the kind open dependency 1 asks for. This comparison used a hand-made alias list and is not a finished reconciliation.
5. Price basis: the source stores `close` on different bases by source (see SPEC_AHIST section 4). The pack rebuilds one split-adjusted, price-only series and adds spin-off and special-distribution adjustments. This is a data-preparation step, not a rule change.

## 3. Incidental exposure declaration (PREREG 5.2(5))

- On 2026-12-30 at 09:47 Asia/Shanghai, while verifying Ray's Task 4 approval in Momentum's chat transcript, Queen incidentally viewed Codex's aggregate 1993-2026 Top1/Top2 summary table in messages `t32u`/`t33u`.
- Queen has never opened `research-exchange/codex/sp500-annual-momentum-20261230/`, never seen any year-by-year 1993-2004 table, and never seen any Rule A (`A-v1.0`, Top 20, 10/11/12-month mean rank, 12 staggered tranches) or 1997-2004 result.
- A-v1.0 rules are frozen from `PREREG.md` (signed 2026-12-05) with no modification.
- Whether this incidental view changes Queen's standing as a blind pack builder is Ray's decision.
