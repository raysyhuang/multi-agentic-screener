# Sign-off: G-v1.6-pilot

| Field | Value |
|---|---|
| Approved by | Ray, in chat with Claude ("我批准 G-v1.6-pilot") |
| Date | 2026-12-27 13:58 Asia/Shanghai |
| Commit holding the approved files | `5d9915a89c72e7d376d4dd417660acf54f389ca7` |
| SHA-256 of `PILOT_v1.6.md` | `158ff589abf5bc6d4b928d75555dc7f25cf050c9b2974e0b8377192157e04f91` |
| SHA-256 of `policy_v1.6-pilot.json` | `47d7901b70a92c3503b1ae43d49e752977ecd881bcc6b545477e4c4c5c7c922c` |

The approved files stay byte-identical; their "DRAFT" lines are superseded by this file.

**Allowed:** the 2016 pilot through Ray's own ChatGPT sign-in, at most 500 calls, $0 extra.
**Not allowed:** the full run, a substitute model, bought credits, a second account, any price from an entry open onward, the locked window, trading.

## Order of work for the builder (Claude Code, on the laptop)

1. Check the Codex version, sign-in, model and every setting in the plan. If sign-in is missing, Ray signs in himself. If a setting cannot be met, STOP and report.
2. Tune the prompt on the 48 tuning releases only. Commit the code, the final prompt and its hash.
3. A fresh Claude Code session writes the labels without seeing any answer. Commit them, or their hash, before the comparison.
4. Run the 300 (235 have a passage) and the 50 repeats. Ray checks 30 labels.
5. Commit the five checks as they are, PASS or FAIL, then STOP.

Release passages and raw event logs stay on the laptop. The repo gets code, hashes, counts and results only, with no account details.
