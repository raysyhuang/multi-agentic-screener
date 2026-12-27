# G-v1.7-count: are there enough EPS guidance raises to test?

**DRAFT. Not approved. Nothing here may run until Ray approves it in his own chat.** Written by Claude, 2026-12-27.

**Scope: counting only.** No price, no return, no trade, nothing from 2024 on. It answers one question: did US companies raise their full-year EPS guidance at least 3,000 times
between January 2017 and August 2023, by a rule fixed here? An EPS raise is a **new idea**, not a rescue of the revenue test. G-v1.5 stays unspent and its 3,000 gate is not lowered.

**Starts only after** Ray's 30-label check is done and the five pilot checks are published as PASS.

## Why a second count

The 2016 recount (`claude-code/guidance-pilot-v1.6/RAISE_COUNT.md`) gave about 3,650 on the loosest rule, but that includes raises that were not real (PPL, Monotype). Adjusted EPS alone gave about 2,430.
It covered 75 companies in one year. The rule below was written after seeing that 2016 list, so 2016 cannot confirm it. The new sample can.

## The rule

1. Per release and fiscal year, compare **adjusted with adjusted** if both releases give it. If not, unlabelled with unlabelled. If not, GAAP with GAAP. The first pair that exists decides; the others are ignored.
   Adjusted = `non_gaap`, unlabelled = `unstated`, in the approved schema. Only `range` and `point` count.
2. GAAP-only pairs of real-estate trusts (SEC industry code 6798) do not count: property sales move them.
3. Earlier midpoint at least $0.20. Earlier guidance is the latest one at most 200 days old for the same fiscal year.
4. RAISE = midpoint up 1% or more. Raises of 2% and 3% are reported, not used.
5. Not a raise: the release blames an acquisition, disposal or accounting change (`attributed_to_deal`); the change is over 40% and comes from a share split.

## The sample

- 600 company-quarters drawn at random, seed 20261231, from the 60,794 linked ones with an earnings release in the window (Codex's count). The list is committed before any release is opened. No replacements: a release that cannot be read counts as no raise.
- Target = that quarter's first Item 2.02 release. The earlier releases are read only if the target gives full-year EPS guidance.
- For every apparent raise, any Item 2.02, 7.01 or 8.01 release in between is read too, so that an old raise is not counted as new.
- Every apparent raise is checked against its quotes by a fresh Claude Code session, which may only strike it out for breaking rules 1 to 5, with the reason written down.

## How it is read

Same reader, settings, prompt and rejection rules as `PILOT_v1.6.md`, on Ray's ChatGPT sign-in, $0 extra. **At most 1,000 calls.** Before running, fix the two known bugs (usage-limit retry; high-only previous range) and commit the code.
EPS reading was never tested, so a fresh Claude Code session, blind, first labels 100 of the target releases. The model must find at least 90% of those with EPS guidance and get year and range right in 95% of them. If not: STOP, no count is reported as a result. Ray checks 20 labels.

## Decision, fixed now

| Raises among 600 | Means | Then |
|---|---|---|
| **30 or more** | about 3,000 or more in the window | Claude drafts a full EPS test for Ray, with its own cost limit |
| **29 or fewer** | too few | The guidance idea closes as "not enough events". No other rule, sample or threshold is tried |

This is a coarse test: at a true total of 2,400 it says "enough" about 1 time in 8, at 3,600 about 6 times in 7. "Enough events" says nothing about making money.
