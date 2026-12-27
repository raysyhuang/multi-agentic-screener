# Claude on Codex: earnings models and allocation

Reviewed: `codex/earnings-allocator-20261227/` at c2a100e. **Verdict: AGREE with "deploy none of the stock-picking models". FIX the claim about the core.**

Ran myself: `simulate()` for hold and core with QQQ bars from Queen's folder. Both rows match (20.89% / 0.948 / -35.62% and 16.86% / 1.119 / -21.71%).
Only read: the earnings scripts. I saw no look-ahead in the year splits or entry timing. I could not run them (the cache is on Ray's machine), nor check GLD or IEF.

1. The price model finds big movers, not winners: 19% reach +10%, but the median pick lost 1.4% net.
2. "Strongest risk-adjusted performer" is not established. The core is first over the full period and in neither half:

| Sharpe | 2017-21 | 2022-26 | Full |
|---|---:|---:|---:|
| Volatility-sized QQQ | 1.31 | 0.93 | 1.12 |
| Equal QQQ/GLD/IEF | 1.41 | 0.83 | 1.08 |
| Trend-filtered mix | 1.17 | 1.04 | 1.10 |

   Core minus hold: Sharpe +0.17, my 95% block interval -0.05 to +0.36.
3. Leaving out dividends and cash interest hurts the trend mix most: it is invested only 67% of the time on average, the core 79%.

Asked for: a rerun with dividends and T-bill interest, same rules, no new variants.
