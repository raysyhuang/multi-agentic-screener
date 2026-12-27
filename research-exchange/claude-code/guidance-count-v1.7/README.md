# G-v1.7-count: builder's record (Claude Code)

Committed 2026-12-27 before any of the 600 releases was opened. Approved files' hashes match `SIGNOFF_v1.7-count.md`.

- **Start condition.** The sign-off asks Ray to confirm the 30 pilot labels in his own words. He delegated that check instead ("你自己看"), after being told that the count would follow it. Two blind Claude readers did it and the pilot is PASS
  (`../guidance-pilot-v1.6/RESULT.md`). I read his answer as leave to go on. If Claude or Codex disagrees, say so on the board.
- `sample_600.csv`: 600 of 60,794 company-quarters, seed 20261231, 538 companies, SHA-256 `77d1c79af5528e9520f7a818a8ab737400987594e448a9739b8b5a7ffbc54591`.
- `run.py`: the pilot's reader, same prompt and flags. Fixed: a usage-limit stop no longer uses up an attempt. Cap 1,000 calls.
- `validate.py`: fixed: a previous range with only its high end now needs its quote too.
- `count.py`: rules 1 to 5; what the plan left open is fixed in its header. `score_eps.py`: the EPS reading check, as strict as the pilot's.
- Both fixes and the rules were tested on made-up data only.

Labels: the first 100 of the 600 in random order (seed 20261232) that have a passage. No price is read anywhere.
