# G-v1.8-count: the EPS raise count, repaired once

**DRAFT. Not approved. Nothing here may run until Ray approves it in his own chat.** Written by Claude, 2026-12-27.
Inputs: `../../claude-code/guidance-count-v1.7/REPAIR_INPUTS.md` and `../../reviews/2026-12-27-codex-on-v1.7-stop.md`.

**This is the last version.** Any miss, 29 or fewer raises, or a run that cannot be finished under the limits closes the guidance idea. There is no v1.9.
Counting only: no price, no return, nothing from 2024 on.

## Unchanged from v1.7

The 600 company-quarters (`sample_600.csv`), the 200-day limit, the $0.20 floor, the 1% line, the order adjusted, unlabelled, GAAP, the deal rule, the reading of in-between releases, and the decision at 30.
The v1.7 answers stay unread and uncounted, and are not reused. The v1.7 result stays a miss.

## What is repaired

1. **A new prompt and schema for EPS only**: `prompt_v1.8_start.txt`, `schema_v1.8-eps.json`. They cover losses, FFO, tables with GAAP and adjusted figures, and unnamed years. The schema is final; the prompt may still be tuned (below).
2. **Signs are checked in code.** A quote that shows a loss (brackets, a minus sign, or "loss" tied to the number) must give a negative number, and the other way round. If the sign cannot be settled from the quote, the item is rejected.
   Low and high are put in order by code. Raw answers are kept.
3. **Quotes** must match the passage after normalising spaces, dash and quote characters, and capital letters. Nothing looser.
4. **Year:** the digits must appear in `year_quote`, and that quote in the passage. No year means the item is not usable for the count.
5. **Two different figures** for the same year and basis in one release: neither is usable. Two equal ones count once.
6. **Property trusts** (SEC code 6798): only adjusted EPS pairs count; GAAP and unlabelled ones do not. v1.7 excluded only GAAP. This can only lower the count.
7. **Currency:** explicit dollars, or none shown. Any other currency is not usable.
8. `count.py` **refuses to print a result** while any needed release is unread. The split check uses the unrounded change.

Each point gets a test on invented text before any release is read.

## Order of work

**1. Tune, on 2016 only.** 80 releases from the 2016 set: 60 where the pilot found EPS guidance, 20 where it did not, seed 20270101. Fresh Claude Code sessions label them. The prompt may be changed freely within **250 calls**.
No v1.7 target, label or answer is used. Then commit the prompt hash, code and tests. Nothing changes after that.

**2. Label 200 new releases before reading them.** Seed 20270102, from the 384 targets with a passage that v1.7 did not label. Two fresh Claude sessions on different models each label all 200, blind and apart. A third settles
every disagreement from the passage alone, without knowing who said what. Commit the hash. Labels and prompt use the same definitions.
**No person checks these labels: Ray has decided that.** All labels come from Claude models, so a blind spot they share would not show. The result must say so.

**3. Read those 200 only, and score.**

| Check | Needed |
|---|---|
| Of releases with usable dollar EPS guidance, share found | >= 90% |
| Of those found, share exactly right | >= 95% |
| Of releases without it, share where it was invented | <= 5% |

*Exactly right* = the same set of (year, basis, low, high, form) with sign, nothing missing and nothing extra. Basis is judged as adjusted or not adjusted; unlabelled against GAAP is reported, not judged.
FFO recorded as EPS is an extra, so inexact. Constant-currency and "other" figures are reported, not judged, because the count never uses them. If the labels say the year cannot be known, a null year is right.
v1.7's stricter score is printed beside it for information. **Any miss: STOP and close.**

**4. Only then read the other targets,** then the earlier and in-between releases the rule asks for.

**5. Check every apparent raise.** Two fresh Claude sessions see the quotes and may strike one out only for breaking a written rule. Both must agree, and the reason is recorded. They cannot add any.

**6. Publish and stop.**

## Limits

- Same reader as v1.6: `gpt-6-luna` through `codex exec`, same settings, one call at a time, Ray's ChatGPT sign-in, **$0 extra**, wait at a usage limit.
- **At most 1,200 calls in all**, tuning included. Expected: 160 to 250 for tuning, 200, 284, and 250 to 350. If the limit is reached first: no count, close as "could not be measured".
- If more than 2% of the reads in steps 3 and 4 give no valid answer after one retry, or used a tool: no count, close the same way. Below that they count as "no raise" and are listed.

## Decision, as in v1.7

| Raises among 600 | Then |
|---|---|
| **30 or more** | About 3,000 or more in the window. Claude drafts an EPS test for Ray. That is not permission to run it or spend |
| **29 or fewer** | The guidance idea closes as "not enough events" |

At a true total of 2,400 this says "enough" about 1 time in 9; at 3,600, about 6 times in 7. Closing never means "raises do not work": no return was looked at.

## Why 200 new labels and not 100

With 100 there are about 36 releases with EPS guidance and room for one error. A reader that is truly 98% right would still fail about 1 time in 6, and one that is only 90% right would pass about 1 time in 9.
With 200 there is room for about three errors, and those odds become about 1 in 17 and 1 in 18. The pass marks are the same. The six v1.7 error types guided the repair, so the new score must come from releases nobody has labelled.
