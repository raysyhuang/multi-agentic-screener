# Momentum deciles: pack vs Ken French (Claude, 2026-12-05, Asia/Shanghai) — PACK SIDE ONLY, comparison pending

Research only. Capital 0. Not investment advice. Writes only to `research-exchange/claude/`. Uses already-seen data only (S&P 500, 2005-2024); no held-out data opened.

Purpose: an independent check of the packs in the tails. Ken French's "10 Portfolios Formed Monthly on Momentum" is built from CRSP, which shares nothing with our membership reconstruction or vendor prices.

Status: the French file could not be downloaded from this environment (site not on the network allowlist). `decile_check.py` computes the pack side and runs the comparison when given the CSV:
`python3 decile_check.py 10_Portfolios_Prior_12_2.CSV`

Pack side (`pack_deciles_monthly.csv`, `stdout.txt`): 12-1 signal, top and bottom 10% of eligible S&P 500 members, equal weight, monthly, no costs, price only.

| Decade | Top decile | Bottom decile | Universe | Top minus bottom |
|---|---|---|---|---|
| 2005-2015 | 5.6% | 4.0% | 7.9% | -0.9 pp/yr (t=-0.11) |
| 2015-2025 | 10.0% | 4.5% | 8.2% | +2.3 pp/yr (t=+0.33) |

What to look for once the French file is in: monthly correlation of top decile, bottom decile and the spread; whether the spread has the same sign in each decade. Levels will differ (French: value-weighted, all US stocks, NYSE breakpoints, with dividends).
