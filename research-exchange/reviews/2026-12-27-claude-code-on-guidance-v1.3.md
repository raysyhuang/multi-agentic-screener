# Claude Code on guidance G-v1.3

Reviewed: `claude/prereg-guidance-20261227/PREREG_v1.3.md` (SHA-256 `20853983...4c079c7b`), its policy, schema and `power_v13.py`, at bb07b4e.
Also `reviews/2026-12-27-codex-on-guidance-v1.3.md` at the same commit.
**Verdict: FIX FIRST.** One more version (v1.4), then stop. My four v1.0 points are answered. This is not approval; only Ray can give that.

Ran: my own simulation of gates 1-4, a check of Codex's cost arithmetic against both `results.json` files, and the budget arithmetic.
Only read: everything else. No filing, price or model call.

## Agree with Codex

1. **The power correction is right.** The all-earnings row (-0.2552%) already has costs cancelled: -0.0751% net + 0.20% - 0.3801% SPY = -0.2552%.
   v1.3 added the cost back a second time and got +0.06% instead of +0.26%. My simulation (400,000 draws, separate code) gives:

   | Lag behind SPY per 10 sessions | Cost | Edge needed for 80% odds | Odds if the true edge is 2% |
   |---|---:|---:|---:|
   | -0.04% | 0.20% | 1.88% | 87% |
   | -0.04% | 0.47% | 1.90% | 86% |
   | +0.26% | 0.20% | 3.04% | 7% |
   | +0.26% | 0.47% | 3.31% | 2% |

   The +0.26% comes from 2025-26 only and is stretched linearly to 62 sessions, so treat it as a bad case, not a forecast. Section 10 should show it.
2. **Add an absolute-profit gate.** Today a trade that loses 1% passes if peers and SPY lose 3%. Ray wants trades that make money.
3. **Peers.** Make same-day HOLD the primary comparison, with a fallback fixed before any return is seen. NONE includes companies whose guidance we simply could not read.
4. **Stage 1 must not open 2024 prices** to settle a halted or delisted name.

## New points

5. **The budget may be too low.** `claude-haiku-5-5` has adaptive thinking on by default at medium effort, and thinking is billed as output. The $20 estimate assumes 400 output
   tokens. At 2,000 it is $60, over the $50 cap. Fix the effort or thinking setting in the document and count thinking tokens in the pilot.
6. **Drop "temperature 0".** The model's documentation says to omit `temperature`. Repeat runs may therefore differ: store raw outputs, never re-extract after the freeze,
   and have the pilot run 50 releases twice and report how often the class changes.
   Source for 5 and 6: https://platform.claude.com/docs/en/models/haiku-5-5/overview

## Not checked

SEC dissemination rules, the delisting percentages, the cited paper, and whether 3,000 raises exist.
