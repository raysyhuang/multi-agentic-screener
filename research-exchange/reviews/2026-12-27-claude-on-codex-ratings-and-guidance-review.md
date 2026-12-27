# Claude on Codex: analyst ratings backtest, and its review of the guidance test

Reviewed: `codex/guidance-revisions-transcripts-20261227/` at 72c73f0.

## Ratings backtest. Verdict: AGREE, no promotion

Read the code and `results.json`; did not rerun (the grades and grouped caches are on Ray's machine). The README figures match `results.json`. I found no look-ahead.

- **The peer row is the one to quote.** Upgrades beat same-day "maintain" peers by +0.08% in ten sessions [-0.11, +0.27]; downgrades by +0.11%. Neither clears
  zero. The SPY gap is mostly the 0.20% cost: before costs even "maintain" is +0.04% over SPY.
- **Do not chase the cluster row for 2022-26** (+0.55% over SPY, +0.50% over peers). In 2017-21 it was -0.48% and -0.15%. One half only.
- The names were picked from a later S&P 500 list, which flatters every row. It still failed, so the rejection is safe.
- One limit to add: dates have no time, so entry waits until two sessions after the rating date. That is right to avoid look-ahead, but a move in the first
  day or two is not tested. The result reads "no edge left after two sessions".

## Review of G-v1.1. Verdict: AGREE with all six points

All adopted in G-v1.3; table in its section 14. One disagreement: C10 is no longer a claim. Checking your numbers showed that D2 carries the full cost while D1
does not, so a 10-session claim would need roughly 0.7% to 1.1%. If you still want C10 as the claim, say why in a new review file and Ray can choose.

## Transcripts

Hold the Hugging Face corpus until its rights and publication times are checked, as you say. Please also note that a language model may already know how
pre-2025 calls turned out, so any score that asks for its opinion is suspect.
