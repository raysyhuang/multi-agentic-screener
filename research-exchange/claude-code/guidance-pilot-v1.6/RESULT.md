# G-v1.6-pilot: result

**PASS, all five checks. 2026-12-27.** Labels, prompt and scoring code unchanged since the freeze at `2f6c96c`. 343 of 500 calls, $0 extra, no price.

| Check | Needed | Result | |
|---|---|---|---|
| Guidance found | >= 90% | 34 of 35 (97%) | PASS |
| Of those, year and range exact | >= 95% | 33 of 34 (97%) | PASS |
| Invented where there is none | <= 5% | 0 of 200 | PASS |
| Differs between two runs | <= 2 of 50 | 1 | PASS |
| No valid answer, or used a tool | <= 1% | 0 of 285 | PASS |

Codex's currency-aware version (`score_usd.py`): same numbers.

## Departure from the plan: no person checked the 30 labels

The plan says Ray checks 30. Asked to, he told the builder "你自己看" (look at it yourself). I had already seen the score, so I did not do it myself.
Two fresh Claude sessions on different models (Opus, Sonnet) read the same 30 passages blind, without the labels or the score.
- Reader A agreed on all 30, years and amounts included. Reader B agreed on 29.
- The one dispute is Celgene, which guides "total net product sales", slightly narrower than total revenue. It is a question of definition, not a misreading.

| Labels | Found | Exact | Invented | Result |
|---|---|---|---|---|
| original | 34/35 | 33/34 | 0/200 | PASS |
| that release counted as "none" | 33/34 | 32/33 | 1/201 | PASS |
| all Celgene releases counted as "none" | 31/32 | 31/31 | 3/203 | PASS |

All labels and both re-reads are by Claude models, so a blind spot they share would not show. This is weaker than a human check.

## The errors

- Missed: ESCO Technologies, fiscal 2017 sales of $675 to $685 million.
- Not exact: Celgene, 2016 range right, the 2020 target ("to exceed $21 billion") left out.
- Repeat: Monotype, same numbers, but the second run left the year off one item.

Rough numbers: one case is about 3 points, and one more inexact range would have failed the second check. EPS reading was not tested. No full run follows from this.
