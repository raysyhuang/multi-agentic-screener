# G-v1.6-pilot: builder's record (Claude Code)

Frozen 2026-12-27, before any of the 300 pilot releases was sent to the model.

| Item | Value |
|---|---|
| Approved files | both hashes match `SIGNOFF_v1.6-pilot.md` |
| Codex | 0.153.4 did not offer `gpt-6-luna`; upgraded once to **0.180.0** before the first call. Sign-in: ChatGPT |
| Settings | `codex_flags.txt`, checked with `--strict-config`. No global `AGENTS.md` exists |
| Final `prompt.txt` SHA-256 | `d56ee19abf16073257abcdbc5f76c80092dbb3d69a449829172408b1b7578f42` |
| `labels.json` SHA-256 (file stays local) | `aa36eba2b377ba9d33ea80ff857b1c4f6c749e7076521665082f38e5a5fb0f7e` |
| Labels | all 235 releases with a passage, order seed 20261229: 35 with full-year revenue guidance in dollars, 200 without |
| Repeats | 50 drawn with seed 20261230 |
| Calls so far | 58 of 500: 2 setup, 2 smoke, 54 tuning. All 56 release calls valid, no tool used |

**Settings beyond the plan's list, all restrictive.** The listed flags left Ray's connected apps (mail, broker and others), skills and sub-agents available to the model, so these are switched off too.
A test call that was asked to use the shell, web search and mail could use none of them. One tool name, `exec`, stays listed but its host is off, so it only returns an error; a call that tries it is rejected.
Codex still adds its own instructions, including today's date, to every call. The empty folder is removed after each call; the event log is kept locally.

**Tuning.** `prompt.txt` is the v1.5 prompt plus two sentences: quote a prior/current table row whole. Before it, 1 of 42 tuning releases lost its revenue item because the quote skipped the prior numbers. After it, 12 of 12 hard ones read right.
"Two to four percent" in words is rejected by the literal number check. Those are growth rates, which the plan does not use.

**Labels.** Five fresh Claude Code sub-agents, each given only the guide and one fifth of the passages. They saw no model answer. They are Claude, not GPT, but they are one reader each, so Ray's 30 checks matter.

**Scoring.** `score.py` was written before any label or pilot answer was read; its fixed choices are in its header. It is strict: a missing or an extra (year, low, high) makes a release "not exact".
