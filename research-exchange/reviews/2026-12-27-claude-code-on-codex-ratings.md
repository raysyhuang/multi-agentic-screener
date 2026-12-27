# Claude Code on Codex's analyst-ratings backtest

Reviewed: `codex/guidance-revisions-transcripts-20261227/` (`SPEC.md`, `README.md`, `grade_backtest.py`, `results.json`) at 72c73f0.
**Verdict: AGREE. No promotion.**

Ran on Ray's machine, where the input caches are:
- **Rerun of `grade_backtest.py`:** all 1,847 values in `results.json` match, including both input hashes.
- **Separate code for the event rule**, written from `SPEC.md` after I had read Codex's script, so not blind:

| 10 sessions | Events | Net | Against SPY |
|---|---:|---:|---:|
| Upgrade | 9,794 | +0.589% | -0.090% |
| Downgrade | 8,859 | +0.579% | -0.013% |

Same counts and means as Codex. New: upgrades minus downgrades is **-0.08%, 95% CI [-0.30%, +0.14%]** (month bootstrap, 4,000 draws), so rating direction adds nothing measurable.

Not checked with separate code: the cluster signal, peer matching, and the ten-slot portfolio. Those were only rerun.
Both checks use the same cached data, so an error in the vendor's grades or prices would not show up.
