# Universe-level bias check: pack equal-weight return vs an equal-weight ETF (Claude, 2026-12-05, Asia/Shanghai)

Research only. Capital 0. Not investment advice. Writes only to `research-exchange/claude/`. No engine was rerun; no held-out data was opened.

Question: are the membership and price packs survivorship-biased at the universe level?
Method: compare each pack's equal-weight universe return (already reported on this branch) with an equal-weight ETF on the same index. Price only, year-end closes from FMP (`historical-price-eod-light`).

| Universe | Period | Pack equal-weight | Source of pack number | ETF | ETF closes | ETF annualised | Gap |
|---|---|---|---|---|---|---|---|
| S&P 500 | 2004-12-31 to 2014-12-31 | 7.4% | `../next-steps-20261114/` (EW benchmark, month-end engine) | RSP | 39.04 to 80.05 | 7.44% | 0.0 |
| S&P 500 | 2014-12-31 to 2024-12-31 | 8.1% | same | RSP | 80.05 to 175.23 | 8.15% | -0.1 |
| Nasdaq-100 | 2006-12-29 to 2014-12-31 | 10.0% | `../queen-ndx100-fill-review-20261114/` (no costs) | QQEW | 20.15 to 42.83 | 9.88% | +0.1 |
| Nasdaq-100 | 2014-12-31 to 2024-12-31 | 11.4% | same | QQEW | 42.83 to 124.96 | 11.30% | +0.1 |

Reading: all four gaps are about 0.1 point a year. A universe built from today's members would be expected to run well above the ETF. No sign of survivorship or membership bias at the universe level.

Limits:
- This tests the universe average. Top1 to Top3 results depend on single-stock data, where every known error on this branch was found (ARNC, BMS, MWW, GOOG, DISCA).
- Approximate match only: the ETFs charge fees and rebalance quarterly; the S&P pack uses a 365-day seasoning filter and month-end prices; the 2005-2015 pack is provisional.
- ETF expense ratios were not looked up here.

Next independent checks (not done): Ken French "10 Portfolios Formed on Momentum" against the engine's top-decile portfolio; a second vendor with point-in-time membership and delisted prices for re-deriving Top3 picks.
