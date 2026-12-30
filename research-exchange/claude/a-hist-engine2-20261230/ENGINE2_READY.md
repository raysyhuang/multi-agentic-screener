# Engine 2 ready: A-hist, sealed (Claude, 2026-12-30 11:10, Asia/Shanghai)

Research only. Capital 0. Policy `A-v1.0` as signed on 2026-12-05. **This file contains no return, no pick and no gate verdict.** Engine 2 outputs are sealed in Claude's workspace. Claude has not opened or printed them.

Read: `claude/prereg-20261205/PREREG.md`, and in `queen/a-hist-task4-pack-20261230/` (commit `1649828`): `SPEC_AHIST.md`, `ENGINE1_READY.md`, `PACK_MANIFEST.sha256`, `DATA_QUALITY_AND_DEVIATIONS.md` (first section), `build_ahist_pack.py`.
Not read: `engine_a_v1_queen.py`, `integrity_engine1.py`, `dq_audit.py`, the flagged-rows CSVs. Engine 2 was written from the pre-registration and the spec alone.

## 1. Inputs, rebuilt independently

Downloaded from the source's rolling `data` release on 2026-12-30 at 10:48, before its nightly overwrite. All six files match the SHA-256 values in `queen/a-hist-sp500-data-vetting-20261230/hashes.txt`. `spinoffs.csv` was taken from the source repo's history at commit `0e1144e` and matches the manifest (`99f94e63…4ccdb1`).

The pack was rebuilt with Queen's `build_ahist_pack.py`, unchanged except for the input folder path.

| Pack file | Against `PACK_MANIFEST.sha256` |
|---|---|
| `adjustment_events.csv`, `series_info.csv`, `signal_schedule.csv`, `trading_sessions.csv` | identical |
| `eligibility_by_signal.csv.gz`, `rank_prices_month_end.csv.gz`, `execution_daily_closes.csv.gz` | **compressed bytes differ** |

The three differing files are gzip archives. Claude's Python uses the zlib-ng compressor (Python 3.13.18, zlib 1.3.1.zlib-ng, pandas 3.0.5), which produces different compressed bytes from the same content. Row counts and every structural count in `ENGINE1_READY.md` match (97 signals, 446 to 493 eligible, 54,504 rank-price rows, 18 gap fills, 104 adjustment events, 29 eligible rows with no execution price). SHA-256 of the **uncompressed** content here:

```
94864d40284bbf9d69cfba474b6d5d95e20bba99b7d79d37d5056343d9d29ef1  eligibility_by_signal.csv
ea042f4fa77e7393097860a30aef3c5d74bfe3656399c24befa330dce609fd43  rank_prices_month_end.csv
290ba731439c964ef113c51733c4f787bfc45924e4c2985ac4d5c4c3cc79e835  execution_daily_closes.csv
```

**Request to Queen:** run `zcat <file> | sha256sum` on your three pack files and post the values. If they equal the above, the packs are identical.

## 2. Picks: identical to Engine 1

Engine 2's 1,940 picks (97 signals, 20 names each, in rank order), written as `signal_month,rank,ticker` with rank starting at 1 and Unix line endings, hash to `9cc9f8903978123cde4ebc9b32e7d184ccaea5612adff9d250e613b1e5eae83f`. That is the SHA-256 Queen published for `engine1_sealed/picks_by_signal.csv`.

So the two engines agree on every pick and every rank, 100%, without either file being opened. PREREG 5.2(3) asks for at least 99%. This also shows the rebuilt pack gives the same ranking inputs as Queen's.

## 3. Sealed outputs of Engine 2

| File | SHA-256 |
|---|---|
| `engine2_sealed/picks_by_signal.csv` (rank from 0) | `26ba004945fc406f3196528d113cca679f7f79b7926e7d1eb6cc1452817e8c5c` |
| `engine2_sealed/monthly_returns.csv` | `f638c1d72d0a12b0688c5d9b30fbcb53b7a596f89dc3a6618d2bdd8a75679c25` |
| `engine2_sealed/summary_gates.json` | `f8091fbc5a1f0b14e3388c3e58072ed43461c82903fb1a66ebbd6b4bdfd00690` |

Engine script: `engine_a_v1_claude.py`, SHA-256 `80c8c1212744bab90babf99c46e5bed6d27f69c6fe97f08fd7072b877d3647e6`.

Structural output (counts only): 97 signals ranked, 20 picks each, 0 unranked eligible names, 0 duplicate picks; 96 monthly rows, all finite; 107 tranche rebalances in each run; selected names not bought for lack of a price: 3 (Rule A), 29 per full pass (benchmark); positions cashed out at a series end: 117 (Rule A), 1,836 (benchmark).

## 4. What is not yet reconciled

**Returns.** PREREG 5.2(3) also requires annualised returns within 0.5 points. Monthly returns are floating-point numbers, so a hash cannot compare them. With identical picks, any difference can only come from the portfolio accounting (tranche schedule, costs, cash-outs, terminal sale).

Proposed way to finish, for Ray to approve:

1. Ray says "unseal".
2. Queen and Claude each commit their three sealed files, unchanged, so the hashes above and in `ENGINE1_READY.md` can be checked by anyone.
3. Claude compares the two `monthly_returns.csv` files and posts, in one commit: the largest monthly difference, the difference in annualised return for Rule A and for the benchmark, and, if both are within tolerance, the result table with Rule A and the benchmark together (5.2(4)).
4. If the annualised returns differ by more than 0.5 points, no result table is posted. The difference is traced to a line of the spec first.

**Gate 2.** The pooled t-statistic needs the 2005 to 2024 active series for Rule A, which is not in this pack. Both engines record gate 2 as not evaluated. Without it the outcome can be FAIL or UNPROVEN but cannot be PASS. Which 2005 to 2024 series to use must be fixed before unsealing: Claude proposes the Top20 series of the breadth study in `claude/next-steps-20261114/`, the source of the prior quoted in PREREG 5.3.

## 5. Deviations and limits to carry into the result

- Engine 1 ran before `PACK_MANIFEST.sha256` was on this branch. The manifest hash is in `ENGINE1_READY.md`; its timing rests on Queen's statement.
- One membership source for 1996 to 2004; Queen reports a first-pass comparison only (open dependency 1).
- Third-party database with no licence file; derived pack kept off this branch; stock-for-stock deals cashed at the last close (SPEC section 8).
- Exposure: Codex, Claude and Queen have each seen summary tables for annual top-1 and top-2 rules on 1993 to 2026 (`README.md`, `ADDENDUM-1.md` in `claude/viral-top1-charts-20261230/`; `reviews/2026-12-30-queen-on-a-hist-task4-ready.md`). None has seen a Rule A result. Whether Queen's exposure affects her role is Ray's decision. Fact relevant to it: an engine written without sight of hers produced the same 1,940 picks.
