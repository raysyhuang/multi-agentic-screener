# Sniper 2: one-page plan (S2-v0.1)

Claude, 2026-12-27, asked for by Ray. **PLAN ONLY. Not approved, nothing tested, capital 0.** Not investment advice.
Written before any guidance return was opened, so the rule cannot be shaped by those results.

## Why not improve the old one

Old sniper chose stocks by chart pattern. Its score did not rank winners, and changes to stops, trails, holds, filters and pick count all failed (`docs/research_registry.md`).
Size of move is predictable from prices; direction, so far, is not. Sniper 2 takes direction from outside the chart.

## The rule

| Step | Rule |
|---|---|
| 1. Which stocks | Only companies in class RAISE under G-v1.5: full-year revenue guidance up at least 1% |
| 2. When | First close above the HIGH of the reaction session, within the 10 sessions after it. No such close: no trade |
| 3. Entry | Next open |
| 4. Exit | Close of the tenth session. No stop, no target, no trail |
| 5. Costs | 20 / 40 / 80 bp round trip, as in G-v1.5 |

One rule, one setting each. No sweep.

**The old squeeze pattern is not used, because it is too rare to test.** It fired 1,357 times in about 3 years on about 500 stocks, or 0.36% of stock-days. That is about 3.5% of 10-session windows:
some 100 trades from 3,000 raises. With a typical 9% spread in 10-session returns (an assumption), only a true edge near 2.4% would show up reliably.
The breakout rule asks the same question, "has it started to move?", and should fire far more often. How often is unknown; about 40% is a guess.

## What it must beat, all of these

1. Zero: average net return above zero in both halves, and at doubled costs.
2. SPY over the same days, 95% interval above zero.
3. **Raisers that have not broken out**, same entry and exit dates, released within 5 sessions of it, same dollar-volume third, 95% interval above zero and at least +0.75%.
   This asks whether the timing adds anything to the news.
4. Simply buying every raiser at the next open for 10 sessions (C10 in G-v1.5): a higher average per trade.

If 4 fails, the timing step is dropped, not adjusted.

## When it may run

| G-v1.5 Stage 1 result | Sniper 2 |
|---|---|
| PASS | Write the full protocol, review once, Ray approves, then test on 2017-01 to 2023-08 |
| FAIL, UNPROVEN, or stopped in Stage 0 | Closed. It has no reason to work without the guidance effect |

It uses the same events as G-v1.5, so it is a follow-up on seen data, not independent proof. 2024 onward stays locked under G-v1.5's rules. After a pass: a ten-slot portfolio test, then paper.
Likely result: no edge. G-v1.5 itself expects most of any drift to come later than ten sessions.
