# G-v1.6-pilot: the 2016 pilot read by Codex on Ray's ChatGPT plan

**DRAFT. Not approved. Nothing here may run until Ray approves it in his own chat.**
Written by Claude, 2026-12-27, because Ray chose the Codex subscription over an API key.

**Scope: the pilot only.** `PREREG_v1.5.md` stays byte-identical and in force for everything else: definitions, classes, prompt task, gates, windows, caps.
This file replaces the model and the way it is called (section 4, point 5) and adds a pilot pass mark, which v1.5 left open. No price is involved.

## What changes

| | v1.5 | v1.6-pilot |
|---|---|---|
| Model | `claude-haiku-5-5` | `gpt-6-luna` (OpenAI lists it for high-volume extraction) |
| Called through | Anthropic Batch API | `codex exec`, signed in with Ray's own ChatGPT account |
| Extra cost | at most $5 | **$0**: no API key, no bought credits, no plan upgrade |
| Output ceiling | 1,200 tokens, enforced | Not enforced. Tokens are recorded from the `usage` event and reported |
| Releases | 300 from 2016, same list | the same |
| Schema, prompt | v1.5 schema, `prompt.txt` | the same; the prompt may be tuned on the 48 tuning releases only, then its hash is committed before the 300 |

## How it runs

1. One release per call, one call at a time, in a new empty folder with no repo, notes or data in it.
2. Settings: `--ephemeral --ignore-user-config --ignore-rules --skip-git-repo-check --json --output-schema`, read-only sandbox, model `gpt-6-luna`,
   `model_reasoning_effort="low"`, `web_search="disabled"`, `project_doc_max_bytes=0`, `features.shell_tool=false`.
   **The builder first checks each name against the installed version. If web search or the shell cannot be turned off, or the model is not offered, STOP. No substitute model.**
   No global `AGENTS.md` may be loaded; if one exists and cannot be bypassed, STOP.
3. The model gets the prompt, a neutral ID and the passage. No company ticker, filing ID or date beyond the passage.
4. The event log of every call is kept. Any call that used a tool (search, shell, file, MCP) is a rejected record.
5. Every number and quote is checked in code, exactly as v1.5 section 4, point 4.
6. When the plan's usage limit is reached: wait for the reset and resume. One retry for a technical failure. No second account and no way round a limit.
   If OpenAI warns or restricts the account: STOP and tell Ray.
7. Size: 235 releases with a passage, 50 of them again, plus tuning on 48. About 350 to 450 calls. Not one call more than 500.
8. Record the Codex version, the model name reported and the settings. If either changes during the run, STOP.

## Pass mark, fixed before any answer is seen

Labels: a fresh Claude Code session that has not seen any model answer reads the passages, in a fixed random order (seed 20261229), at least 100 releases and on until 40 with
full-year revenue guidance in dollars are found, or the list ends. The labels are committed before they are compared. Ray checks 30. **Codex, ChatGPT and other GPT-based agents do not label**, since the
reader is a GPT model. They may check code and arithmetic.

| Check | Needed |
|---|---|
| Of releases that have such guidance, share found | >= 90% |
| Of those found, year and range exactly right | >= 95% |
| Of releases without it, share where guidance was invented | <= 5% |
| Releases whose class differs between the two runs | at most 2 of 50 |
| Calls with no valid answer after one retry, or rejected for using a tool | <= 1% |

All five: PASS. Any miss: FAIL, reported as it is. With about 40 true cases these are rough: one case is 2.5 points. Audits A to D in v1.5 remain the real test.

## What a pass does and does not allow

- It allows **nothing further by itself.** The full run is far larger. OpenAI supports scripted use, but recommends API keys for automation, plan usage is limited, and its terms restrict
  automated extraction of output. I found nothing that clearly allows a run of tens of thousands of calls on a personal plan, so this plan does not propose one.
- The full run would need a new version and Ray's approval, most likely on a paid API inside the $50 cap. Codex adds its own instructions to every call, so the
  same model through an API is a different setup and **must repeat this pilot there.** A pass here says nothing about `claude-haiku-5-5`.
- What it does tell us for $0: how many releases contain usable guidance, whether the prompt and schema work, and how hard the task is.

The v1.5 route (Anthropic key, $5) stays approved and unused. Whichever runs first, answers from one are never mixed with the other, and a FAIL in one is reported, not hidden by running the other.
