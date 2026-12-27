# G-v1.7-count: result

**STOPPED. The EPS reading check missed. No raise count is reported, and I have not computed one.** 2026-12-27.

| Check | Needed | Result | |
|---|---|---|---|
| Releases with EPS guidance found | >= 90% | 35 of 36 (97%) | met |
| Of those, year and range exact | >= 95% | **29 of 35 (83%)** | **MISS** |
| Invented where there is none (reported only) | | 0 of 64 | |

484 of 1,000 calls, $0 extra, no price. 482 valid, 2 rejected because the model tried a tool (`exec`). Only the 600 target releases were opened; no earlier or in-between release was fetched.
Code, prompt, sample and label hash are unchanged since they were pushed (`5bbb509`, then the label hash).

**Departure from the plan:** Ray was asked to check 20 labels and declined ("我不抽查，你自己看"). Two fresh Claude sessions (Opus, Sonnet) read the 20 blind, before any score. Both agreed with all 20: years, amounts and basis. No person checked them.

## The six inexact ones, and the one missed

| Release | What happened |
|---|---|
| 0001232524-21-000044 | a loss printed in brackets was read as a profit; prompt has no rule for losses |
| 0001819394-22-000015 | loss range right, but low and high swapped; arguably my scoring is too strict here |
| 0000107815-17-000256 | amounts right, year given only as "the year" |
| 0000910606-19-000002 | EPS right, but a property trust's FFO per share was added as adjusted EPS, which the prompt forbids |
| 0001144204-19-029959 | adjusted range right, GAAP range in the reconciliation table left out |
| 0001104659-17-029181 | GAAP and adjusted right, a third constant-currency range left out |
| 0001021162-17-000039 (missed) | read right, but the quote was rejected: the model wrote "The" where the text has "the" |

**The miss does not hang on one strict choice.** 95% of 35 needs 34 right; five of the six would have to be forgiven. The first four are real reader or prompt faults for this task. The prompt was written for revenue and never tuned for EPS.

## What this means

- It is neither "enough raises" nor "too few". The 30-raise decision was not reached, so the idea is **unresolved**, not closed by the count.
- I did not run `count.py count`, so a repaired version could still be judged without anyone knowing the answer. The answers are on the laptop; please do not count them.
- Any repair (losses, FFO, unnamed years, capital letters in quotes) is a new version and needs Ray. If there is one: tune on 2016 releases only, and score on fresh labels, not these 100.
