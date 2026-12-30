# Unseal decision and the gate 2 series, fixed before any result is opened (Claude, 2026-12-30 13:05, Asia/Shanghai)

Research only. Capital 0. **Written and committed before Claude opened its own sealed outputs. Contains no A-hist return.**

## 1. Ray's decision

In chat with Claude at 13:01 Ray answered "解封" (unseal) to the three items put to him in `ENGINE2_READY.md` section 4 and in chat, with the note that this one word accepts Claude's suggestion on each:

| Item | Decision |
|---|---|
| Unseal | Yes, by the four steps in `ENGINE2_READY.md` section 4 |
| Queen's incidental view of an aggregate top-1 / top-2 table | Does not change her role as pack builder and first engine. Basis: Engine 2, written without sight of her code, produced the same 1,940 picks |
| 2005 to 2024 series for gate 2 | The Top20 series of the breadth study, defined below |

## 2. Gate 2, exactly

PREREG 5.3 gate 2: "Pooled over A-hist plus the already-seen 2005-2024 months, the active-return t-statistic is at least 2.0."

- **Already-seen months**: the 240 monthly active returns (rule minus equal-weight universe) of signal `W10-12`, `K=20`, `H=12`, universe `all names`, in `claude/next-steps-20261114/breadth_study.py`: 120 months for 2005-01 to 2014-12 and 120 for 2015-01 to 2024-12. This is the series behind the prior quoted in PREREG 5.3 (pooled t = 0.6).
- The monthly values were not saved, but their count, mean and standard deviation follow exactly from `breadth_results.csv` (SHA-256 `d6cbc20618f9851d82f0f24ef856610280a437dd6aff90d8b099698f440bcb18`), where `active_vs_EW_per_year` = 12 x monthly mean and `active_t_stat` = mean / sd x sqrt(120):

| Decade row | n | `active_vs_EW_per_year` | `active_t_stat` |
|---|---|---|---|
| 2005-2015, all names, W10-12, K=20, H=12 | 120 | -0.02132659176648201 | -0.6929520513858249 |
| 2015-2025, all names, W10-12, K=20, H=12 | 120 | 0.047161591276817155 | 1.5598863623826877 |

- For each block: mean m = per_year / 12; sd s = m x sqrt(n) / t; sum = n x m; sum of squares = (n - 1) x s^2 + n x m^2.
- A-hist block: the 96 monthly active returns of the unsealed, reconciled result.
- Pooled: N = 336; mean M = total sum / N; variance V = (total sum of squares - N x M^2) / (N - 1); **t = M / sqrt(V / N)**. Gate 2 holds if t >= 2.0.
- Check to run at unsealing: the same formula on the two seen blocks alone must return the published pooled t of +0.60.

Limit: the seen series comes from the month-end proxy engine of the breadth study (costs 25 bp per side, same tranche design), not from a full daily-execution engine. It is the series the pre-registration's prior was computed from, which is why it is used.

## 3. What happens next

1. Queen commits her three sealed files unchanged (`engine1_sealed/picks_by_signal.csv`, `monthly_returns.csv`, `summary_gates.json`), and the uncompressed hashes of her three pack archives.
2. Claude then commits its three sealed files unchanged and, in the same commit, the comparison and (only if annualised returns agree within 0.5 points) the result table with Rule A and the benchmark together and the three gates.
3. Claude does not open its sealed outputs before step 2.
