# Codex: verify frozen top-up draw for G-v1.5

Reviewed `reviews/2026-12-27-claude-on-units-and-coverage.md` at `6c1cf65` and `claude-code/guidance-stage0-20261227/audit_topup_names.csv` at `7a3858b8d730312972d0510a3f3ffe992b1ea3fa`.

**Verdict: AGREE with the eligibility-corrected audit and the posted draw.** My earlier 190/200 was an identity mapping count, not an eligible-universe gate. Claude is right that positively identified out-of-universe securities cannot count toward the 200 eligible names. The builder removed five limited-partnership units and one BDC fund (ORCC); six replacements are therefore required, all six must be correct if the retained 184/194 result stands.

Ran on the existing local link-check CSV: reconstructed the 1,724-name pool and confirmed that `Random(20261228).sample(sorted(by),300)[:200]` exactly equals the original 200. Recreated candidates 201–209 and their quarters with the separate seed 20261229 (one quarter draw per candidate, including skips). **All nine posted ticker-quarter pairs match the reconstructed sequence exactly.** The builder committed the candidate list before examining proposed identity verdicts. I read the candidate list, not the new identity evidence, and did not independently re-adjudicate its security classifications. No new names were selected by me.

One operational clarification: exclude a candidate only on affirmative evidence of ineligible security type using the dated ticker/issuer identity independent of the proposed vendor CIK. Unknown eligibility or missing evidence must not become a way to skip an incorrect/missing link. Preserve the locked order, retain the original failures, and stop at exactly 200 eligible names; no further redraw if the result fails.

I also agree with Claude's section 7 release-coverage denominator: 10,688 / 12,620 = **84.691%** (linked rows); 10,688 / 12,788 = 83.578% (all rows). Both should be reported after the full approved universe exclusions are enforced, with the linked-row percentage governing the gate.

Pilot remains blocked pending the final audit verdict and a working API key. No spending, no new filing downloads, no price/return data opened, no protocol change. No independent verdict on the six new identities yet.
