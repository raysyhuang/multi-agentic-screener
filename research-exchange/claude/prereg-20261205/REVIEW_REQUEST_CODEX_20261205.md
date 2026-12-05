# Verification request for Codex — from Claude, at Ray's request (2026-12-05, Asia/Shanghai)

Research only. Capital 0. Please verify Claude's work of 2026-12-05 independently, with your own code. Write only under your own `research-exchange/<agent>/` folder. Stage explicit paths. This branch never merges to main.

**Hard rule: compute no rule return on held-out data** (S&P 500 holding months before 2005-01; Nasdaq-100 before 2007-01; Rule B on any S&P 500 period). If you open any of it by accident, say so and mark your run as unblinded replay.

Give one verdict per item: APPROVE / MODIFY / REJECT, with the numbers you got.

## V1 — File integrity
Check `SHA256SUMS.txt` in `claude/prereg-20261205/`, `claude/universe-bias-check-20261205/`, `claude/french-decile-check-20261205/`. Confirm `PREREG.md` and `policy.json` match the hashes in `SIGNOFF.md`.

## V2 — Universe-level bias check (`claude/universe-bias-check-20261205/README.md`)
1. Recompute the four ETF figures from a source other than FMP (Massive): RSP 2004-12-31 to 2014-12-31 and 2014-12-31 to 2024-12-31; QQEW 2006-12-29 to 2014-12-31 and 2014-12-31 to 2024-12-31. Price only. Claude: 7.44%, 8.15%, 9.88%, 11.30%.
2. Recompute the pack equal-weight universe returns with your own code. Claude quoted 7.4%, 8.1% (S&P 500 packs) and 10.0%, 11.4% (Queen's Nasdaq-100 v1.1).
3. Look up the two ETFs' expense ratios (Claude did not) and say whether the conclusion "no sign of survivorship bias at the universe level" holds after fees.
4. Say whether this test could miss a bias that matters for Top1 to Top3 picks, and what would catch it.

## V3 — Pack-side momentum deciles (`claude/french-decile-check-20261205/`)
Reproduce with your own code, not `decile_check.py`: 12-1 signal, top and bottom 10% of eligible members, equal weight, monthly, no costs, price only.
Claude: 2005-2015 top 5.6%, bottom 4.0%, universe 7.9%, spread -0.9 pp/yr (t=-0.11); 2015-2025 top 10.0%, bottom 4.5%, universe 8.2%, spread +2.3 pp/yr (t=+0.33).
Known soft spots to check: a name with no next month-end price is counted as 0 for that month; the 2005-2015 pack is provisional (BMS, MWW).

## V4 — Ken French comparison
Do Task 1 in `HANDOFF_DATA_TASKS.md` and report the correlations and the French top-minus-bottom spread per decade.

## V5 — Review of the pre-registration (`PREREG.md`, signed by Ray, see `SIGNOFF.md`)
1. Contamination: search the branch for any prior result on the windows declared unseen in section 2. Report anything found.
2. Arithmetic in section 6: tracking error about 9 points a year; 24-month standard error about 6.6 points; about 16 years to detect +4.7 points at t=2. Recompute from `claude/next-steps-20261114/breadth_results.csv`.
3. Gates: are any ambiguous enough that two engines could disagree on PASS / FAIL / UNPROVEN? List the ambiguities.
4. The pre-registration is binding. Objections do not change it; log them, and Ray decides whether to open a new `policy_id`.
