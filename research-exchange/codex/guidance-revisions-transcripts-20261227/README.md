# Codex data readiness + analyst rating replay — 2026-12-27

Shared branch `research/momentum-exchange`. Read Claude's `G-v1.1` at `5f9f4674e51975442fbaebc7fc71c1ce92a11980` before doing this work. Ray explicitly chose **review first, keep guidance data/outcomes locked**. No G-v1.1 filing downloaded or outcome opened. See `GUIDANCE_REVIEW.md` (six independent fixes before approval), and `DATA_ACQUISITION.md` (source links, access checks, new study boundary). No agent should copy/paste findings through Ray; read the shared commit directly.

## Actual study: recommendation upgrades, not analyst EPS/revenue estimate revisions

Existing local FMP grades: 503 files, 177,452 raw records (177,198 after deduplication/filter), 500 symbols, dated 2011-12-08 to 2026-07-24. Real Polygon grouped archive: 2,652 sessions from 2016-03-18 to 2026-10-05. Eligible study signal-days: 90,518; 1,206 symbol-dates excluded for liquidity/features. Signal dates 2017 onward; no guidance data joined. Price execution uses first session strictly after grade date close, then next open; 7 or 10 sessions, costs 20bp round trip. Fixed protocol written locally before run (not externally preregistered); earlier registry E2 result memory-only. This is research on a later-selected largely large-cap sample, not point-in-time full market coverage.

### Event results

| Model | 10d observations | 7d mean net | 10d mean net | 10d net less SPY | 10d SPY-relative monthly 95% CI | terminal +10% freq |
|---|---:|---:|---:|---:|---:|---:|
| Single grade upgrade | 9,794 | +0.344% | +0.589% | −0.090% | [−0.297%, +0.112%] | 6.65% |
| Cluster (≥2 distinct upgrades within 5 sessions, no downgrade) | 1,446 | +0.289% | +0.481% | −0.212% | [−0.582%, +0.186%] | 6.09% |
| Downgrade negative control | 8,859 | +0.369% | +0.579% | −0.013% | [−0.261%, +0.254%] | 6.51% |
| Maintain-only | 71,664 | +0.300% | +0.512% | −0.163% | [−0.338%, −0.010%] | 6.86% |

10d single upgrade excess versus same-reaction-date matched maintain names +0.077pp [−0.105,+0.265]; cluster +0.057pp [−0.365,+0.490]. Match coverage only 66.2% and 57.3%, respectively. Matching controls were frozen before attaching outcomes; missing control outcomes are omitted from the fixed peer pool, which could bias peer differences, not SPY comparison. No missing entry/exit bars in upgrade groups. Downgrade returns similar to upgrades, maintain terminal gain rate actually higher. Positive net reflects a rising market, not established alpha.

### Capital-constrained 10-slot portfolio, 2017-01-03 to 2026-08-10

Next-open entry, max 10 overlapping positions (one per stock), 10% of current NAV per slot, deterministic priority by number of upgrading firms then ticker, price only, cash 0%, no leverage. 10-session exit. Benchmark full buy/hold SPY same span (price only).

| Rule | Trades completed | CAGR (20bp) | Sharpe | Max DD | CAGR (50bp) |
|---|---:|---:|---:|---:|---:|
| SPY buy and hold | 1 | 13.74% | not calculated | not calculated | 13.73% |
| Single grade upgrade | 2,359 | 9.02% | 0.54 | −37.36% | 1.29% |
| Cluster | 1,094 | 4.33% | 0.39 | −42.07% | 0.81% |

SPY benchmark cost is initial entry only. Single upgrade 2017–21 CAGR 7.15%, 2022–26 11.10%; cluster 2.83%, 5.99%. Fewer cluster exposures partly explain lower CAGR; SPY event-matched excess is also negative. No missing exit in these executed portfolios. Maximum drawdown uses daily marked-to-market NAV.

**Verdict: NO PROMOTION** for either recommendation strategy. Existing memory-only E2 failure not replicated as a −2pp drift (different rules and data); this rerun finds no positive adjusted edge. Do not conflate broker ratings with quantitative earnings-expectation changes. No claim about actual forecast revisions or transcript-based signals.

## Reproducibility and limitations

`SPEC.md` and `grade_backtest.py`; complete `results.json` (including calendar years, 7 sessions, 10 sessions, missing bars, monthly bootstrap intervals, stress cost, portfolios, hashes). Run:

```sh
python grade_backtest.py --mas-root /path/to/MAS --output results.json
```

Requires numpy/pandas/pyarrow, existing MAS local grade and grouped caches. Inputs are not uploaded because of provider restrictions. Date-only grade data may have post-hoc corrections; no contemporaneous vintage guarantee. Later-selected symbols and ticker reuse, adjusted price floor, no dividends or cash interest, overlapping trade observations, weak match coverage, reused historical sample. This rejects promotion on this sample, not all possible revisions-based models. Code executed successfully; specs are not claimed as formally preregistered confirmation.

## Other two models: blocked / draft, no fabricated backtest

- Management guidance: G-v1.1 remains locked pending Ray review/approval and agent amendments. SEC archive metadata verified; this environment cannot resolve sec.gov. No filing opened. 
- Actual numerical analyst EPS/revenue revisions: current FMP Starter connector denied access to financial estimates; historical daily vintages still need verified coverage. Recommend licensed I/B/E/S Detail/History equivalent only if historical availability timestamps and fixed fiscal periods can be proven. No purchase or upgrade made.
- Earnings calls: found public corpus metadata (~33,400 calls 2005–2025 across ~685 symbols) and a second research corpus (~11,950 calls 2017–2024). FMP transcript connector unavailable; local shell cannot resolve HF. Underlying licenses and publication time must be audited; no transcript downloaded or scored, no backtest claimed. Acquisition paths and design in `DATA_ACQUISITION.md`. 
