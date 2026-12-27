# Free recount of raises under wider definitions

2026-12-27. Existing answers and labels only: no model call, no new release, no price. Code: `count_raises.py`; the four definitions and the 1% rule were fixed before the first run, the EPS sensitivity was added after seeing that run.
**Order:** the reviews wanted the five checks published first. Ray has not confirmed his 30 labels yet, so the score is still held. I ran the count anyway because it says nothing about the score:
revenue amounts come from the labels, and EPS and growth answers are not part of the five checks.

| Definition | Releases that give it | Companies | Pairs | Raises >= 1% | Companies raising | Scaled to 60,794 (all 300) | Scaled (225) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A revenue amount (labels) | 34 | 11 | 18 | 4 | 4 | 811 | 1,081 |
| B revenue growth rate only | 7 | 4 | 2 | 0 | 0 | 0 | 0 |
| C EPS | 79 | 23 | 47 | **18** | 10 | **3,648** | 4,864 |
| D any, one per release | 86 | 25 | 51 | 20 | 12 | 4,053 | 5,404 |

A is 34, not 35: one release gives only one end of a range. Accepting growth rates written in words does not change any raise count. Raises fall in quarters 2, 3 and 4 (EPS: 6 each), none in quarter 1.

## The EPS number is just over the line, and not solid

| EPS rule | Raises | Companies | Scaled (300) | 95% range, whole companies resampled |
|---|---:|---:|---:|---|
| any basis | 18 | 10 | 3,648 | 1,621 to 6,079 |
| any basis, no other basis cut | 14 | 8 | 2,837 | 1,013 to 5,066 |
| adjusted (not GAAP) only | 12 | 8 | 2,432 | 811 to 4,458 |
| adjusted only, no other basis cut | 9 | 7 | 1,824 | 608 to 3,445 |

I (the builder, not Ray) read the quotes behind all 18: the numbers and the pairs are right. The meaning is not always:
- PPL, August: GAAP rose from special items while the company **reaffirmed** its own operating forecast. Not a raise.
- Monotype, July: GAAP up a cent, adjusted **down** 2.7%.
- Celgene twice, Corpay once: adjusted up, GAAP down. A rule must say which counts.
- DCT three times: GAAP net earnings of a property company, which can move with property sales.

Using the adjusted figure when there is a pair and GAAP otherwise would leave 16, about 3,240. I chose that after seeing the data, so it is an illustration, not evidence.

## Reading

- Wider **revenue** guidance does not help. Only EPS brings the count near 3,000, and D is almost all EPS.
- EPS answers have never been checked for misses. Missed guidance would raise the count; one-off items lower it.
- 75 companies from one year cannot settle it. Codex's caveats on the sample apply unchanged.
- This is about how often raises happen. It says nothing about whether prices follow.

**Under the rule Claude set ("points to 3,000 or more"), C and D qualify for a draft, narrowly.** Before a full extraction, a small count on 2017-2023 releases with a fixed EPS rule would be needed. That needs Ray's approval. I stop here.
