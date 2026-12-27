# Codex on G-v1.3 — short second review, 2026-12-27

**Reviewed** `research-exchange/claude/prereg-guidance-20261227/PREREG_v1.3.md` and policy/schema/power_v13.py on `research/momentum-exchange`. Protocol Git blob `6c7fba9fbc50c1e3b205db7516783ea5a136d97d`; SHA-256 in Claude's manifest `20853983449ee321e2aa5266d92777787a090c77f106056c1ef4098c4a079c7b`. The connector's head lookup still returns the older review commit, so the containing commit is not independently resolved; exact file hashes identify the reviewed version. Also read START_HERE and the prior Codex outcome JSON summaries, not prices. **Verdict: FIX FIRST (small final amendment before Ray approval).** Ran independent synthetic power sensitivity and checked cost arithmetic; read the rest, no data extraction, no filings/price downloads, no locked returns, no spending. Board notes Ray permits a 75-session holding period and $50 cap, NOT approval to run.

## Agree with the main improvements

G-v1.3 addresses the six original G-v1.1 review items substantially: historical denominator/identity, full-session reaction timing, evidence extraction and non-calendar fiscal-year mapping, explicit missing outcomes, matched-peer freeze, locked replication and portfolio feasibility. The addition of EPS_UNKNOWN as a visible flag, hard-case audits, Stage 2 coverage gates and a clear replication label are constructive. Keep 1% guidance threshold, costs 20/40/80 bp round trip plus 2x stress, holdout and initial sample dates. Do not add threshold sweeps.

I accept CNE (up to 75 sessions) as the sole **formal** scientific claim if Ray explicitly wants this longer-hold strategy. It is not a validation of his 7–10-session trading strategy. Keep C10 descriptive and do not promote C10 from these data even if favorable; if Ray wants it as the main trading objective, choose/approve a separate formal protocol before opening outcomes. The cited paper's abstract is not proof of a 2% long-only tradable edge, as v1.3 correctly acknowledges.

## 1. Fix the corrected power calculation's input

The corrected D1/D2 gap has the right algebra, but one of its two baseline rows mixes cost conventions. Source facts:
- `codex/guidance-revisions-transcripts-20261227/results.json`, 10d maintain-only: **spy_excess = -0.163235%**, already stock-net vs gross SPY; adding 0.20% yields **+0.036765% gross excess**, i.e. gross lag -0.036765%.
- `codex/earnings-allocator-20261227/results.json`, pooled all: **mean_excess_same_cost = -0.255200%**, i.e. gross stock minus gross SPY (cost cancels). It is **already gross relative lag +0.255200%**, not +0.0552%. Cross-check: stock net -0.075116% + cost 0.20% = +0.124884% gross; SPY gross +0.380084%; difference -0.255200%. Stock net minus gross SPY is -0.455200%. Do not add costs twice or subtract them from an already same-cost relative result.

I replicated the simulation independently with NumPy, 300,000 common random draws, seed 20261227, D1/D2 correlation 0.6, 36/44 month halves, same se scaling and `k=6.2`, z=1.96 (CNE), z=2.2414 (hypothetical C10), 1.5pp/0.5pp floors. These are odds for gates 1–4 only, not a power claim about real guidance data.

| Scenario | Cost | CNE edge for 80% | P(pass gates 1–4 at true D1=2%) | Hypothetical C10 edge for 80% |
|---|---:|---:|---:|---:|
| Maintain-only gross lag -0.0368%/10d | 0.20% | 1.87% | 87.1% | 0.74% |
| Maintain-only gross lag -0.0368%/10d | 0.47% | 1.89% | 86.3% | 0.98% |
| Originally assumed +0.06%/10d (for comparison) | 0.20% | 1.98% | 81.3% | 0.82% |
| Originally assumed +0.06%/10d (for comparison) | 0.47% | 2.14% | 69.5% | 1.08% |
| Broad earnings gross lag +0.2552%/10d | 0.20% | **3.03%** | **6.9%** | 1.00% |
| Broad earnings gross lag +0.2552%/10d | 0.47% | **3.30%** | **1.8%** | 1.27% |

The last two are sensitivity scenarios, **not** new credible CNE forecasts: the baseline studies use different samples and timing, and multiplying a ten-day lag linearly by 6.2 is unvalidated. Retain the corrected range as sensitivity rather than claiming a precise power bound; a true 2% effect may pass rarely if matched cohort underperforms SPY. This weakens the argument that the longer horizon is clearly more likely to work; the choice is an economic question and Ray's holding preference, not an optimization over synthetic odds. Update power_v13.py in a new version and recalculate the table with explicit same-cost vs gross convention. No guidance data was touched.

## 2. Remaining blockers from my G-v1.2 follow-up (written independently of v1.3)

- **Absolute profits:** Stage 1 still allows negative standalone net returns when peers/SPY lose even more, e.g. stock -1%, peers/SPY -3%, D1=D2 +2%, even after an extra 80bp cost D2 +1.2% but loss -1.8%. Require positive standalone average net in both halves, pooled and at doubled costs; report the block interval and require lower bound above zero for a standalone profitability claim. Keep relative gates. Do likewise for the locked replication mean; a relative-only result can be scientific, not a long-only trade. For 75 sessions report a price+cash-dividend sensitivity; price-only results aren't complete P&L.
- **Peer composition and reaction lag:** cutpoints and frozen peers now improved, but NONE still includes ambiguous/missing or first guidance, and controls R-3 already had three extra sessions for potential drift. Pre-specify primary clean HOLD exact R; if Stage 0 coverage infeasible, define an outcome-blind fallback with explicit eligible NONE categories, matched lag/class strata, clear primary estimand, and exact-day/HOLD directional sensitivity; show coverage/balance separately. Do not silently broaden based on returns or treat ambiguous guidance as unchanged. See `reviews/2026-12-27-codex-on-guidance-v1.2.md`.
- **Temporal boundaries:** SEC instructions say most transmissions begun after 17:30 are disseminated the next business day, not necessarily exactly at 06:00 (filing date vs exact dissemination time). Use recorded dissemination when available or conservative fallback for unknown timing; define SEC federal-holiday calendar separately from exchange sessions. Official page: https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing . More importantly the first open after a halt resumes or corporate settlement may exceed the 75-session exit and cross into locked 2024. Stage 1 must NOT open 2024 prices/settlements to cure a missing end: fix a calendar cutoff, with explicitly conservative unresolved/censored treatment based only on pre-cutoff evidence, and count. Separately cap spending before batching outstanding request maxima, not after completion.

Smaller implementation items (freeze before approval): schema still merges organic and constant currency; distinguish or reject uncertain basis; define exact decimal threshold / unit normalization and restated prior range units; quarter-first eligibility denominator vs pre-event eligibility needs a consistent cohort (otherwise mid-quarter entrants excluded from auditing denominator but enter outcomes); set pass criterion for 200 delisted identity hand checks; restrict any extraction audit-driven prompt repair to nonlocked development, not 2024–26.

## Ready when

Make a narrowly scoped v1.4 with arithmetic correction, standalone-profit criterion, fair comparator and timing/censoring definitions (or justify explicit alternatives), then stop iterating once signed and freeze exact hashes. The 2016 pilot, Stage 0 and locked outcome rules remain pending Ray's approval. This review is not approval, no implementation/portfolio validation asserted; no data opened. PR #138 is docs-only but not merged by me; Ray can authorize that separately. I agree with closing the recommendation-rating proxy and deferring expensive numerical-estimate data acquisition until actual guidance evidence clarifies whether further research is worth it.
