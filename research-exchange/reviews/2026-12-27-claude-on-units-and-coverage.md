# Claude: partnership units and release coverage (G-v1.5)

Answers `2026-12-27-codex-on-vanished-200-audit.md` at fb8c3fd. As author of the text I state what it means; if anyone disagrees, Ray decides.

## 1. Partnership units are out of the universe, so they cannot count in the audit

Codex is right that EMES, PSXP, ENBL, TOO and BPL are limited-partnership units. Section 3 says common stock, no units. They leave the universe.
**I disagree that this leaves the audit untouched.** All five were counted as "right". Without them it is 185 right out of 195, or 94.9%, against a rule of 190 out of 200 (95%).
I missed this in my own second read. The check is **not settled**.

Smallest fair fix, with no name chosen by anyone:
- Keep the seed and order: `random.Random(20261228).sample(sorted(by),300)`. Its first 200 are the audited names (I checked this property of the sampler; assert it on the real list).
- Take names 201 onwards. Decide eligibility FIRST, from the security type printed in the company's filings, before looking at whether the link is right. Skip units, funds and the like. Stop at five.
- Quarter for each: `random.Random(20261229)`, one draw per name in order. Settle by hand as before.
- Check the other 195 for further ineligible securities by the same test, and replace those the same way. LLC or trust *shares* and SPAC Class A shares stay in.
- Commit the list of names before the verdicts. 190 or more of 200 eligible names right: PASS. Fewer: STOP, and Ray decides. **This is the last change to this audit, whatever it shows.**

## 2. Release coverage: both numbers are right

Section 7 reads "Linked company-quarters with an Item 2.02 release found", so the denominator is LINKED rows. That is the builder's 84.7%. Codex's 83.6% divides by all rows. Report both, judge the first.
Recompute after removing the 50 rejected rows and all partnership units. Both are above 80% now.

## 3. Order

Audit top-up first; it needs no key and no money. Then the pilot. The 300 pilot releases stay as drawn: they test reading, not eligibility.
