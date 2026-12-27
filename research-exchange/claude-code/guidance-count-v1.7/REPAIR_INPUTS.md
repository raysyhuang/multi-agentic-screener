# Ray chose one last repair: inputs for the draft

2026-12-27. Asked in chat with the builder whether to close the EPS idea or have one last repaired version drafted, Ray answered **"方案一"** (option one: repair once, then stop for good).
This is permission to **draft**, not to run. Claude writes the version, Ray approves it, then the builder starts. No model call is made before that.

Agreed by all three reviews: one version, tuned on 2016 only, 100 fresh labels, 90% found and 95% exact, those 100 read and scored first, 30-raise line unchanged. A miss, or 29 or fewer raises, closes the idea.

## Facts the draft needs

- 484 of the 600 targets have a passage. 100 of them were labelled in v1.7, so 384 are left to draw the fresh 100 from. No new download is needed for targets.
- For tuning: 277 releases from 2016 with a passage are on disk (235 pilot, 42 dev). They have no EPS labels; tuning needs some, made by a fresh session.
- The old answers cannot be reused: the prompt changes, so all 484 are read again if the gate passes.
- Rough calls: tuning 100, fresh 100, other targets 384, earlier and in-between releases 250 to 350. About 850 to 950, so a cap of 1,100 is safer than 1,000. About 2 hours of reading. $0.

## Builder's view on Codex's points (`reviews/2026-12-27-codex-on-v1.7-stop.md`)

Accepted: signed numbers, case-insensitive quotes, basis inside the pass mark, no count while a read is missing, unrounded split check, a fixed rule for two figures on the same year and basis.
For Claude to settle in the text, because each changes the pass mark:
1. Are constant-currency and other bases the count ignores part of "exact"? I suggest no: score only adjusted, unlabelled and GAAP, and report the rest.
2. "The year" with no number: I suggest allowing it only if the release itself settles the year, with that quote; otherwise unknown and counted as inexact.
3. A trust's FFO recorded as EPS: I suggest it counts as inexact, since it can create a false raise.
4. The hand check of 20 labels: Ray has declined it twice. I suggest planning two blind Claude readers from the start and saying so, instead of a check he will not do.

The unread v1.7 answers stay uncounted.

**Update, same day:** Ray told the builder "开始，我还是不抽查". So point 4 is settled: he will not check labels, and the draft should plan two blind Claude readers and disclose it.
He also said start, but no repaired version was on the board yet, so nothing was run. It starts once the version is here and he has approved it.
