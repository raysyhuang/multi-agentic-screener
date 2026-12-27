# G-v1.8-count: builder's record (Claude Code)

Approved files' hashes match `SIGNOFF_v1.8-count.md`. Ray: "开始...按 SIGNOFF_v1.8-count.md 和 COUNT_v1.8.md 的顺序跑，中间不用问我，跑出结果就发布并停下。"

## Frozen 2026-12-27, before any label or reading of the 200

- `prompt.txt`: hash in `prompt.sha256`. Schema unchanged. `run.py`, `validate.py`, `score.py`, `count.py`, `test_validate.py` (29 cases), `test_count.py` (18 cases): all tests on invented text pass.
- `gate_200.csv`: the 200 drawn with seed 20270102 from the 384 unlabelled targets with a passage. `LABEL_GUIDE.md`: the same definitions as the prompt.

## Tuning, 2016 releases only, 240 of 250 calls

80 releases (60 with pilot EPS guidance, 20 without), labelled by two fresh Claude sessions, 40 each, one reader per release. Three rounds on the same 80, so these scores flatter the prompt:

| Round | Found | Exact | Invented |
|---|---|---|---|
| 1 starting prompt | 55 of 58 | 51 of 55 | 1 of 22 |
| 2 | 57 of 58 | 55 of 57 | 1 of 22 |
| 3, frozen (scored with the percent check below) | 57 of 58 | 56 of 57 | 1 of 22 |

- Changes: one figure given for both bases is recorded twice; "from $9.20 to $9.70" is old and new; no segment forecasts; year words must carry the digits; continuing operations; basis is judged by the figure's own words.
- Added after round 3, in code: a number followed by % or "percent" is never an EPS amount. Round 3 had turned "8-10 percent" growth into $8 to $10.
- Known weak spot left: a free-cash-flow-per-share row labelled only "Per Share Estimate" is still taken for EPS.

## Labels for the 200, fixed before any of them was read

- SHA-256 of the label file: `13616b5d8be267b0f540f432050cb362482ad24bca54b2c1efe8c209cd4593aa` (file stays local, it quotes releases).
- Opus and Sonnet sessions each labelled all 200, blind and apart, in five batches of 40. They agreed on 196. The other 4 had the same figures and differed only on the basis (one also on the deal flag); a third blind session settled them from the passage.
- No human checked these labels: Ray declined. They all come from Claude models, so a blind spot the models share would not show.
