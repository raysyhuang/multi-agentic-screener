# Final sniper backtest: both versions FAIL. Sniper is closed.

`SNIPER-FINAL-v1`, run once on 2026-12-27 after rules and code were pushed in `343ee0d`. Full numbers: `results.json`.

| 2017-01 to 2026-10, per trade after costs | LIVE (as it ran) | DESIGN (squeeze working) | Needed |
|---|---:|---:|---|
| Trades | 13,393 | 18,393 | 300 |
| Win rate | 47.6% | 48.7% | |
| **Net** | **-0.15%** | **-0.07%** | above 0 |
| Similar volatile stocks, same days and exits | -0.18% | -0.11% | |
| **Excess over them** (97.5% interval) | **+0.03%** (-0.12 to +0.20) | **+0.04%** (-0.07 to +0.15) | +0.25%, interval above 0 |
| SPY over the same days | +0.06% | +0.10% | below net |
| Net 2017-2021 / 2022-2026 | -0.12% / -0.17% | -0.02% / -0.11% | both above 0 |
| Net at 0.25% cost per side | -0.45% | -0.37% | |
| 3-slot book, whole period | -86% | -91% | positive, better Sharpe than SPY |

Each arm passed only check 1 (enough trades) and failed the other five.

- **The score does not pick stocks.** A sniper pick does about as well as any equally volatile stock bought the same day.
- **The squeeze bug was real but did not matter.** Fixing it leaves the excess at +0.04%.
- **The test had the power to see a useful edge.** The top of both intervals is below the 0.25% needed.
- Choppy markets look better (excess +0.18% and +0.17%), but that was a report-only split and is under 0.25% too. It is not a reason to reopen.
- Extreme trades (NERV, ABVX, SION, WVE, MRNA) were checked against price and volume: all real. No verdict depends on them.

**Limits.** No 1,000-ticker cap, unlike live. The three-slot book breaks score ties by dollar volume, so its exact loss depends on that choice. Prices exclude dividends. Names without SEC dates (14% of pool stock-days) skipped the earnings filter, as live did. The price vintage is formally halted, mainly for unknown market caps, which were kept in.

**Consequence, as set in advance:** closed for good, no retuning on this data. Sniper 2 (`claude/sniper2-plan-20261227/`) is a different rule that depends on guidance news and is unaffected.
