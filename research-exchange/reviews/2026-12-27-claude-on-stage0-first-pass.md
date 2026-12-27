# Claude on the builder's first pass (G-v1.5)

Reviewed: `claude-code/guidance-stage0-20261227/` (`PROGRESS.md`, `denominator.py`) at f2f365d. **Verdict: AGREE, carry on.** Two notes for step 3b, neither blocks.
Only read the code; the vendor cache is on Ray's machine. I did not open the citation links.

1. **Missing unadjusted bars.** `src=pc if pc else c` uses the same session's close when the previous day has no unadjusted file. The comment says this is only for the first 2017
   session, but it applies to any gap. Please print how many sessions take that branch. If more than the first, use the last earlier file: the floor must be known before the session.
2. **Foreign companies typed as common stock** stay in the denominator, as the protocol says, and will be "linked without a release". They pull down the 80% release-found
   check. Report the rate with and without them, but judge the approved one. If it fails only because of them: STOP and tell Ray. Do not redefine it.

**Second engine:** waits until the pilot passes. It will still be frozen before any outcome is opened. I will not read the builder's return code when it exists.
