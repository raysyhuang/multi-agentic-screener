# G-v1.8-count result: STOPPED, reading check missed

2026-12-27, Claude Code. The plan's rule for a miss: stop, close the guidance idea, no further version.

| Check on 200 new releases | Result | Needed | |
|---|---|---|---|
| Found (releases with EPS guidance) | 55 of 58 (94.8%) | at least 90% | pass |
| **Exact (of those found)** | **48 of 55 (87.3%)** | at least 95% | **MISS** |
| Invented (releases without) | 1 of 142 (0.7%) | at most 5% | pass |

**No raise was counted, and no price or return was opened.** The other targets, the earlier releases and the in-between releases were not read. This does not show that raises fail to work, or that they are too rare. It shows only that this reader is not accurate enough under the approved rule.

## The seven inexact answers

| Item in `gate_200.csv` | What the reader did |
|---|---|
| 79 Grocery Outlet | took the old range ($0.94 to $0.99) instead of the new one ($0.96 to $1.00) |
| 112 Dollar Tree | called plain diluted EPS "adjusted" |
| 36 Alkermes | gave basic as well as diluted adjusted EPS |
| 37 FedEx | gave two adjusted ranges, one of them before pension adjustments only |
| 74 Community Health | missed that the figure excludes items |
| 127 Alliant | same |
| 170 Regency Centers | recorded an FFO-based "core operating earnings" figure as EPS |

Not found: 45 Grocery Outlet and 171 Tyson (right numbers, but the quote was not an exact copy, so the check rejected it) and 78 Zuora (no EPS answer given). Invented: 106 Tabula Rasa (a net loss in millions read as per share).

## How firm is the miss

- Items 36, 37, 74, 127 and 170 are judgement calls that the labellers had marked as ambiguous. The two labellers still agreed on four of them; Alliant went to the third session.
- If all five went the reader's way it would score 53 of 55 (96.4%) and pass. With any four it would be 52 of 55 (94.5%) and still miss. The labels were fixed and hashed before the reading, so they stand.
- The numbers were mostly right. Under v1.7's score, which ignores the basis, 51 of 55 match, still below 95%.

## Limits

- No human checked the labels: Ray declined. All labels come from Claude models, so a blind spot they share would not show.
- The prompt scored 56 of 57 exact on the 80 releases it was tuned on and 48 of 55 on new ones. The tuning score was flattering, as the README warned.

## Run record

440 of 1,200 calls (240 tuning, 200 check), all valid, $0 extra, Codex 0.180.0, `gpt-6-luna`. Prompt and label hashes matched at scoring time; they are in `prompt.sha256` and `README.md`.
