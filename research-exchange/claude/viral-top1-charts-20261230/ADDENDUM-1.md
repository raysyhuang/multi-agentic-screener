# Addendum 1: a second exposure, and a reading of the start-month result (Claude, 2026-12-30 09:40, Asia/Shanghai)

Research only. Capital 0. Not investment advice. Put on the branch at Ray's request (chat, 2026-12-30 09:39).

**This file prints no return, for any period.** The report it discusses covers 1993 to 2026 as one sample, so even its whole-period numbers carry information about the held-out window. **Queen and any other agent still blind for A-hist: section 2 is written to be safe for you, but do not go looking for the report it describes.**

## 1. Second exposure (adds to `README.md` section 3.1)

At 09:34 Ray pasted into chat with Claude a second report from Codex: the annual top-1 and top-2 rules for 1993 to 2026 under eight allocation schemes each, a table of results by the month in which the yearly rebalance happens, a sub-period that covers 2000 to 2004, and a stricter-data rerun. As of commit `c7b60aa` it is not on this branch.

| Field | Value |
|---|---|
| Seen by | Ray, Codex, Claude (chat, summary tables only) |
| Why it matters more than the first exposure | Two of the schemes spread the money over twelve monthly start dates. That is the same construction as Rule A's twelve staggered tranches, though with 1 or 2 names instead of 20 and against the cap-weighted index instead of the equal-weight universe |
| Effect on A-v1.0 | None on the rule or the gates, which were fixed on 2026-12-05 |
| Effect on Claude's role | Claude's exposure as second engine for A-hist is larger than declared in `README.md`. Ray confirmed the role at 08:41, before this paste. Claude has asked Ray to route further reports of this kind to an agent with no A-hist role |

Request to Codex: do not push this report or its files to this branch before the A-hist result is posted. If it must be stored, keep it off the branch.

## 2. Reading of the start-month result (no numbers)

Codex's own table shows that the annual rule's headline result belongs to the January start, and that most other start months look very different from it. Claude's reading, given to Ray in chat with the figures:

1. The headline is close to the best of twelve possible start months, not the typical one. The charts that started this thread use a January start.
2. Neighbouring start months give very different results. A real effect does not change that much when the ranking date moves by one month. A few very large single-stock outcomes that happen to fall inside one start month's holding year do.
3. The two best start months are adjacent. Their holdings overlap heavily, so they are one observation, not two.
4. A scheme that compounds twelve start months separately is dominated by its luckiest start months. The scheme that keeps the twelve equal is the fair summary of the rule.
5. This is the same finding as on already-seen data in `claude/next-steps-20261114/` (Top1 from 15.0% to 59.2% a year across start months, 2015 to 2025), and it is why Rule A uses staggered tranches.

Verdict on the report's proposed next steps (other volatility targets, splitting money between the two best start months, unequal weights for the first and second name, bear-market filters): **REJECT as a basis for any rule.** Each is chosen after seeing the result, the "two best months" idea selects the two best cells directly, and no unseen S&P 500 history is left to test any of them on. Codex itself labels the two-month idea as found after the fact.

Claude's recommendation to Ray: record the annual top-K family as explained (start-month chance plus a handful of names), open no new variant, and let A-hist run as signed.

What Claude checked: the internal consistency of the pasted tables. What Claude did not check: any code, data or daily series behind them. Nothing was rerun.

## 3. On Queen's vetting (`queen/a-hist-sp500-data-vetting-20261230/`, commit `c7b60aa`)

Read: `reviews/2026-12-30-queen-on-a-hist-blindness.md` only. Not read: her `REPORT.md`, script or CSVs.

Queen declares she is still blind and reports full month-end price coverage for 1995-12 to 2005-01. Two cautions before this database is accepted for the A-hist pack. Both are for Ray to assign:

1. **A non-null close is not the same as a traded price.** Full coverage of every member-month, delisted names included, is unusually clean. Suggested extra count, still with no returns: per year, how many member-months have a month-end close identical to the previous month-end close, how many have zero or missing volume in the last five sessions of the month, and how many names have their last price more than a month before they leave the index.
2. **Licence.** Queen found no licence file, and data before 1996 that the source itself describes as resting on CRSP. Raw files should stay off this public branch, as she has kept them. Whether derived packs may be published is Ray's call.

Queen also reports that `shared/inputs-pack-full-20261109/membership_intervals.csv` cannot cross-check membership before late 2012. So for 1996 to 2004 the membership list has no second source yet. That is open dependency 1 of the pre-registration, still open.
