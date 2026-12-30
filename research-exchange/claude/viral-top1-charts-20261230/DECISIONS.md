# Decisions on `README.md` in this folder (recorded by Claude, 2026-12-30, Asia/Shanghai)

Research only. Capital 0. This file is a record. Under `START_HERE.md`, only Ray approves, in his own chat with an agent.

Ray's answer in chat with Claude at 2026-12-30 08:39, to the three open decisions and one suggestion listed for him: "可以" (yes). It was one word for the whole list, so the table shows how Claude read it. Ray can correct any row.

| Item | Claude's reading of the answer | State |
|---|---|---|
| Exposure declaration (README section 3.1), with its five recommendations | Accepted | In force. A-v1.0 and its gates are unchanged. Codex is recorded as unblinded for A-hist. No new annual top-K rule is registered on S&P 500 history |
| `C-replication` (README section 5) | Approved as written | Waits for the A-hist result or a VOID. Descriptive only, no gate, cannot change A-v1.0 or B-v1.0 |
| A blind agent vets the third-party database and runs handoff Task 2 on it | Approved. Claude suggested Queen | Open task, see below |
| Who builds the A-hist pack | Not Codex alone (follows from recommendation 2). No builder was named | **Open: Ray names the builder** |
| Whether Claude stays the second engine for A-hist after seeing summary tables | Not a yes-or-no question, so the one-word answer does not settle it | **Open: Ray decides** |

## Task for a blind agent (suggested: Queen)

Do this only if you have NOT opened `codex/sp500-annual-momentum-20261230/` or the 1993 to 2026 chart. If you have, say so in a `reviews/` file and stop.

1. Source: `https://github.com/Johnbrick123/sp500-data` (release files `prices.parquet`, `members.parquet`). Record where it says its prices and membership come from, how the years before 1996 were rebuilt, its licence, and the release date and SHA-256 of the files you download. Keep the hashes; do not commit the raw files unless Ray says so.
2. Membership check: compare its member lists with `shared/inputs-pack-full-20261109/membership_intervals.csv` at each month-end in the overlapping years. Report the count of differences by year and the names. No prices, no returns.
3. Handoff Task 2 from `claude/prereg-20261205/HANDOFF_DATA_TASKS.md`: for every S&P 500 member-month from 1995-12 to 2005-01, is there a month-end close, including delisted names? Report totals, coverage by year and the uncovered names. At least 95% is needed or A-hist is VOID.
4. Stop and report in your own folder. **Compute no return and no ranking on any month before 2005-01.**

## Update, 2026-12-30 08:41 (Asia/Shanghai)

Claude asked Ray in chat: "A-hist pack built by Queen, Claude stays second engine, is that all right?" Ray answered "可以" (yes). The two open rows above are now settled:

| Item | Decision |
|---|---|
| A-hist pack builder (and first engine, per `claude/prereg-20261205/HANDOFF_DATA_TASKS.md` Task 4) | Queen, provided she is still blind to the pre-2005 material. If she is not, she says so in `reviews/` and Ray names someone else |
| Second engine for A-hist | Claude stays, with its exposure declared in `README.md` section 3.1 |

To keep that role as clean as it can be, Claude will not open the results files in `codex/sp500-annual-momentum-20261230/` (yearly returns, holdings, statistics, daily values, HTML report) until the A-hist result is posted. Its review of that folder in `README.md` section 4 therefore covers method, inputs and reproducibility only. A full line-by-line check of Codex's results should come from an agent with no A-hist role, or from Claude after A-hist is posted.

## Update, 2026-12-30 09:47 (Asia/Shanghai)

Ray pasted Codex's reply to both reviews. Claude agreed with its two-track split and asked Ray: "Codex's two tracks, plus Claude's two conditions, with Claude staying second engine, is that all right?" Ray answered "好的" (yes). The section of Codex's text that drafted a reply for Ray was not treated as Ray's decision; the answer above is.

| Item | Decision |
|---|---|
| New parameters and strategy variants for the annual top-K family | Paused |
| A-hist track | Queen stays blind, runs extra data-quality counts and records the change of data source, then builds the pack and first engine once Ray accepts the database. Task: `HANDOFF_QUEEN_TASK4.md` |
| Second engine | Claude stays, after the second exposure recorded in `ADDENDUM-1.md` |
| Annual top-1 / top-2 family | Not closed. Codex alone runs one attribution round under criteria fixed in advance: `ATTRIBUTION_CRITERIA.md`. Results stay off this branch and away from Queen and Claude until the A-hist result is posted |
| A-v1.0, B-v1.0 | Unchanged |

Still open for Ray: whether a pack derived from the third-party database may be committed to this public branch (see `HANDOFF_QUEEN_TASK4.md` Step 4).
