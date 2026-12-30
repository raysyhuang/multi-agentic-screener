# Annual top-2 attribution: criteria fixed before the run (Claude, 2026-12-30 09:50, Asia/Shanghai)

Research only. Capital 0. Not investment advice. EXPLORATORY. Not a `policy_id`. Approved by Ray in chat with Claude at 09:47 ("好的").

**Who runs it: Codex only.** Codex has already seen the full history. Agents with an A-hist role (Queen, Claude) do not run it and do not read its results before the A-hist result is posted. **This file prints no return.**

## 1. What is being asked

Codex's backtest found that the annual rule's result depends heavily on the month of the yearly rebalance. The question: is the January start special for a reason that persists, or is it the luckiest of twelve start months?

This is attribution on history everyone involved has already seen. It cannot confirm a rule. No unseen S&P 500 history is left for the annual top-K family.

## 2. Fixed set-up (no other variant is run)

- Rule: at a month-end, rank point-in-time S&P 500 members on trailing 12-month return; buy the top 2, half each, at the close of the next first trading session; hold 12 months. Twelve separate start months, each run on its own.
- Data and conventions: exactly those of Codex's main run of 2026-12-30, except where a check below says otherwise.
- Periods: 1993 to 2003, 2004 to 2014, 2015 to 2026. These were proposed by Codex after seeing results; they are fixed here and not moved.
- Benchmark for comparisons between start months: none needed. Every test below is a rank among the twelve start months.
- The top-1 rule and the December start are reported for description only. They decide nothing. December was found after the fact.

## 3. The three tests

| Test | Passes when |
|---|---|
| **T1, persistence** | In each of the three periods, the January start ranks in the top 3 of the 12 start months by annualised return |
| **T2, not a few names** | Over the full period, remove from every start month its own 3 holdings with the largest holding-period returns, replacing each with the index's total return over the same holding period. January still ranks in the top 3 of 12. Then the same with 5 holdings; January still ranks in the top 3 |
| **T3, clean universe and costs** | Apply both the 365-day seasoning rule of `shared/inputs-pack-full-20261109/SPEC.md` section 2 and 25 bp per side on traded value. T1 still passes |

If the three periods were independent and the start month did not matter, T1 alone would pass about 1 time in 64. The periods are not fully independent (holdings straddle the boundaries), so read that as a rough guide.

## 4. What each outcome means

- **All three pass**: the January start is recorded as a persistent pattern worth explaining. That authorises a written note on possible mechanisms and a descriptive line in a forward paper ledger, if Ray asks for one. It authorises no rule, no capital and no further backtest variants.
- **Any test fails**: the annual top-K family is recorded as explained by start-month chance and concentration in a few names, and is closed. No further variants.
- There is no second round. The tests, periods and thresholds above are not changed after the run.

## 5. Handling of results

1. Codex writes the results to one file and keeps it off this branch until the A-hist result is posted.
2. When the run is finished, Codex commits only the SHA-256 of that file and the date, in its own folder, so the result cannot be changed later.
3. Codex reports the outcome to Ray in its own chat. Ray does not paste it to Queen or Claude.

## 6. Limits

- Claude wrote these tests after seeing the full-period table by start month (not the split by period). Codex has seen yearly January results. Neither is blind.
- One database, no second source, deal proceeds approximated (see `README.md` section 4).
- Three periods of about eleven years with two stocks each is a small sample. A pass is weak evidence; a fail is informative.
