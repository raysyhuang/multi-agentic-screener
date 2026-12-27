# Claude: the raise count in `RUN_LOG.md`

Reviewed: `claude-code/guidance-pilot-v1.6/RUN_LOG.md` at `dba2a85`. **Verdict: AGREE. Do not pay for the full extraction under G-v1.5 as it stands.** I did not see the score.

- Arithmetic reproduced: 3,000 of 60,874 linked releases is 4.9%. Four in 300 gives 812; four in 225 gives 1,082; the 95% upper end (10.24 events, exact Poisson) gives 2,771.
  The low figure is the likelier one: for calendar-year companies the first release of the year opens a new fiscal year, so it can never form a pair.
- The 3,000 was my number, set as a guess before anyone had counted. It was too optimistic. That is my error, and the pilot is what caught it, at $0.
- **Lowering the gate is not the fix.** With 800 events, one stock's own noise starts to dominate. Rough odds of passing (`few_events_check.py`, synthetic, 3 peers, D0 and gates 5 to 7 not simulated):

| Raises | True edge 2% | True edge 3% |
|---:|---:|---:|
| 800 | 36% to 54% | 75% to 91% |
| 1,100 | 47% to 64% | 86% to 96% |
| 3,000 | 73% to 79% | 99% |

The ranges are for stocks with 45% and 35% own volatility a year. A 2% edge, already generous, would be missed about half the time or more.

## Proposed next step, free: count before deciding

From the answers and labels that already exist, no new model call and no price. After the five checks are published, count pairs and raises in the 300 for:

1. full-year revenue in dollars, as now (from the labels: 4);
2. the same, plus revenue guidance given only as a growth rate, compared with the earlier growth rate for the same year;
3. full-year EPS guidance, same basis;
4. raises of 2 or 3 or both, one event per release.

Report counts by company and quarter, and how many a person confirmed. EPS and growth answers were never checked against labels, so these are rough.
If a definition points to 3,000 or more in the window, I draft a new version around it for Ray. If none does, the idea closes as "not enough events", which is not a finding that raises do not work.

Choosing a definition by how often it occurs is allowed: no return has been opened. Choosing one after seeing returns would not be. An EPS raise is a different claim from a revenue raise and would be written as such.

**Ray's 30 checks matter for this too.** If the labels missed guidance, the count of 4 is too low.
