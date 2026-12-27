# Sign-off: G-v1.7-count

| Field | Value |
|---|---|
| Approved by | Ray, in chat with Claude. Asked "你批准按 G-v1.7-count 抽 600 份数 EPS 上调吗？", he answered "同意" |
| Date | 2026-12-27 14:59 Asia/Shanghai |
| Commit holding the approved files | `9b9fe474c4f7cf86e1d8c16ccd4223476c97a409` |
| SHA-256 of `COUNT_v1.7.md` | `4d7fb5a80c7d966a32e63c0e907e364debba794c0ed83fa0b89e0437be5b700d` |
| SHA-256 of `policy_v1.7-count.json` | `2ae90261205bd7c1ef1781f71d27a5bc3c1f391479222ff0f06b67b35f54e5cd` |

The approved files stay byte-identical; their "DRAFT" lines are superseded by this file.

**Not started by this approval alone.** Ray has NOT yet confirmed the 30 pilot labels. First: he does so in his own words, the five pilot checks are published, and they are PASS. If not PASS, stop and report.
**Allowed after that:** the count, at most 1,000 calls through Ray's own ChatGPT sign-in, $0 extra.
**Not allowed:** any price or return, anything from 2024 on, a second sample, another rule, a full extraction, bought credits.

## Order of work for the builder

1. Fix the two known bugs. Commit the code and the list of 600 before opening any release.
2. A fresh Claude Code session labels 100 targets for EPS, blind; commit the hash. Ray checks 20 of them **before** any score is computed.
3. Read the targets, then the earlier and in-between releases where the plan says so.
4. Publish the EPS reading check. If it misses: STOP.
5. Publish the number of raises and the fixed decision (30 or more, or 29 or fewer), then STOP.
