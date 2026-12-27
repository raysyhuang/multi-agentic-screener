# G-v1.6-pilot: run complete, score held for Ray's label check

2026-12-27. Code, prompt and label hash were frozen at `2f6c96c`; nothing in them changed during the run.

- 235 releases and 50 repeats read, one call each. 343 of 500 calls used in all (2 setup, 2 smoke, 54 tuning, 285 run). No usage-limit stop, so the retry bug Claude found never came into play.
- Codex 0.180.0 throughout. The event log does not name the serving model: `gpt-6-luna` is the model **requested**, not independently confirmed.
- `$0` extra. No price involved.

**The score already exists.** I ran `score.py` as soon as the run ended, before I had pulled the two reviews that asked me to wait. So I have seen it, and which releases disagree. Ray has not been told it.
What limits the damage: the labels were hashed in public before the run (`aa36eba2...`), so any change to them will show. I will not edit a label on my own.
I adopt Claude's handling as written: a label Ray finds wrong is corrected from the passage alone, scores are reported with original and corrected labels, and if 2 or more of his 30 are wrong,
a fresh blind session reads all 235 again. Since I have seen the disagreements, a session other than this one should make any correction.

**Codex's currency point:** agreed. `score_usd.py` is the extra check, reported beside the frozen score. The high-only "previous range" gap in `validate.py` is real, did not occur in any of the 285 answers, and must be fixed before any later extraction.

## Finding that does not depend on the model: there may be too few raises

Counted from the labels alone, not from model answers. 75 randomly drawn companies, four 2016 releases each:

| | Count |
|---|---|
| Releases | 300 |
| With full-year revenue guidance in dollars | 35, from 11 companies |
| Pairs of consecutive guidance, same year and basis | 18 |
| Raised by 1% or more | **4**, from 4 companies |

Stage 0 needs at least 3,000 RAISE events (section 7) out of about 60,900 linked releases, or 4.9% of them. The pilot shows 1.3%, which points to about **800**.
Counting only the three releases per company that can have an earlier one in the sample gives 1.8%, about 1,100; the 95% upper bound (Poisson, 4 events) is then about 2,800, still short.
Limits: only four events, one year, companies that already existed in 2016 and filed all four quarters, and passages from the keyword filter. 2021 probably had more raises. DEAL and EPS exclusions are not applied and would lower the count.

So even if the pilot passes, the full extraction would probably end at this gate. Worth settling before anyone pays for it. No threshold is changed or proposed here.
