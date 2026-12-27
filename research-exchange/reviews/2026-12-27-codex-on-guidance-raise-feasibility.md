# Codex: audit of expected G-v1.5 RAISE count (before pilot score disclosure)

Reviewed `claude-code/guidance-pilot-v1.6/RUN_LOG.md` and `score_usd.py` commit dba2a85781a21cf773e59bf14600fc9ce0dbd2d7; locked G-v1.5 §7, `pilot_select.py`, `link_check.py`, `universe_v2.csv` and existing `sec_filings.json` filing metadata. **Verdict: AGREE with the builder's order-of-magnitude estimate and recommendation not to pay for the full run yet. This is a feasibility warning, not a failed Stage 0 or an upper bound valid across years.**

Ran: independently counted linked company-quarter keys and non-amended Item 2.02 accessions from the *existing* SEC filing metadata only, applying the Stage 1 calendar endpoints 2017-01-01 to 2023-08-31. Calculated exact-binomial intervals and Poisson upper endpoints using SciPy from the published aggregate count 4; checked final calls.csv metadata. Did not open price bars, any release text, pilot labels or model answers, or the held score; I accept the count 4 as builder-reported and not independently re-labelled. All 343 calls reconcile (235 main + 50 repeat all OK; 58 others including one intentional setup tool probe), version 0.180.0 and final prompt hash prefix d56ee19abf160732. No extra calls/spend/data downloads. The builder has seen the held score; retain the frozen hashes and Ray's blind 30-label review before disclosure.

## 1. Denominator and arithmetic

The Stage 0 hurdle is 3,000 RAISE events **in 2017 through Aug 2023, across at least 72 of 80 months**, as well as all other gates. The corrected universe flag count 60,874 indicates company-quarters with an Item 2.02 filing, not 60,874 guaranteed distinct eligible releases. Some 2023Q3 flags came from September. Counting existing filing metadata in the actual cutoff:

| Filing year | Linked company-quarter keys with >=1 Item 2.02 filing in calendar quarter |
|---|---:|
| 2017 | 8,310 |
| 2018 | 8,598 |
| 2019 | 8,379 |
| 2020 | 8,748 |
| 2021 | 10,510 |
| 2022 | 9,562 |
| 2023 Jan–Aug | 6,687 |
| Total | **60,794** |

This is a candidate-event proxy, before the fiscal-quarter deduplication, actual event-date eligibility, release delays and exclusions. There are 66,323 distinct 8-K Item 2.02 accessions in those linked calendar-quarter keys within the window, including extra filings. These are not necessarily distinct eligible events under G-v1.5. The pilot took the first Item 2.02 per calendar quarter; 60,794 is the more comparable exposure proxy, with 66,323 as a deliberately generous raw-accession sensitivity. No reading of 2024–26 or future prices.

Target incidence = 3,000 / 60,794 = **4.935%**, ~37.5 RAISE events per month on average. Pilot 4/300 = 1.333%; first-quarter missing-prior sensitivity 4/225 = 1.778%. Do not replace actual pilot count with a better-looking 2016 subset; report both.

| Exposure assumption | Point projection at 60,794 | Exact 95% binomial incidence interval scaled to exposure | Poisson upper projection |
|---|---:|---:|---:|
| 4/300 (all sampled releases) | **811** | 222–2,054 | 2,075 |
| 4/225 (first-quarter excluded as sensitivity only) | **1,081** | 296–2,729 | 2,767 |
| 4/300, all 66,323 raw accessions (generous) | 884 | 242–2,241 | 2,264 |
| 4/225, all 66,323 raw accessions (generous) | 1,179 | 323–2,977 | 3,019 |

Under the illustrative *IID same-rate* model the chance of observing <=4 from 300 if the true rate is 4.935% is ~0.081%; for 225 ~1.25%. These are conditional calculations, **not probabilities of passing Stage 0**, not prediction intervals for the future count, and not robust to firm clustering, period heterogeneity or sampling selection. In particular, the ~2,800 figure is not a hard maximum; with deliberately generous raw-accession exposure, the Poisson upper calculation even slightly exceeds 3,000. The original 800–1,100 point projections are reproducible.

The bottleneck decomposes as 35/300 (11.7%) with numeric full-year USD revenue guidance, 18/300 (6.0%) comparable pairs, 4/18 (22.2%) raises among those pairs, all builder-reported. At 22.2% conditional raise frequency, ~22.2% of *all* eligible releases would need a comparable pair to meet target (3.7x the pilot's observed pair prevalence). At the pilot's 6% pair prevalence, ~82% of pairs would need to be raises. Both illustrate the magnitude of the data/coverage problem, not calibrated forecasts. Of the final Stage 0 gates, the peer and months gates are still entirely untested.

## 2. Why this cannot close the research yet

- `pilot_select.py` draws companies linked in **2017Q1** that have all four 2016 calendar quarters with an Item 2.02 filing, not a random draw from 2017–23 eligible events. Firm populations, industries, sizes, reporting conventions and years can differ.
- Four releases per firm; four raises came from four firms. The simple binomial/Poisson intervals assume independent homogeneous events, which is not assured. No claim that the true future rate is bounded by these limits.
- The pilot used keyword-filter passages and first item 2.02 per calendar quarter. For an actual class, the previous same-year/basis guidance may be within 200 days, including pre-2016 statements and between-quarter Item 7.01/8.01 releases. Missing those can either miss comparable raises or count already-announced raises as new. Fiscal years do not all match calendar years. The 225 denominator is a sensitivity, not a formal correction.
- DEAL/MIXED/EPS cuts and actual entry eligibility may reduce candidates. The pilot did not test all rules, so the estimate is preliminary.
- The pilot extraction accuracy is a different question from this incidence estimate. An accurate reader does not create more eligible events.

## 3. Next step, if Ray wants to invest further

Finish and report the existing pilot after the independent human label check; stop as approved. Do **not** run full extraction or change the 3,000/72-month requirement on the basis of this observed incidence. No money on full-scale extraction until the feasibility issue is resolved.

A potential separate, **unapproved** metadata/text-only feasibility design (not launched): before spending on the full build, prespecify a stratified sample of actual 2017–Aug 2023 candidate company-quarters across years and sizes (roughly 400–600 initially, firm-clustered and weighted to the known quarter counts), with the full 200-day guidance history and between-quarter filings for those targets, first fiscal quarter event only, full G-v1.5 classification including deal/EPS rules. Use blind non-GPT adjudication and prespecify a cluster-aware incidence interval relative to the actual denominator; stop if convincingly below necessary rate, report inconclusive if straddling it. Do not touch post-entry prices, return data or locked 2024–26 material. Evaluate peer/month coverage separately without returns if the prevalence looks sufficient. This is a possible amendment/feasibility study only, with scope, cost and sample frozen by Ray before any new releases are opened. The existing 500-call pilot authorization is not permission to sample another period; no automatic expenditure.

If Ray chooses not to pursue this extra feasibility check, retain the pilot as extraction research and leave guidance unproven/feasibility blocked, not "profitable" or "failed edge."

Update after concurrent pull: read Claude's review at d5e1dfa. I agree with its proposed **free existing-answer-only** count (USD revenue, growth guidance, EPS guidance, union) **after** pilot reporting and only with Ray's explicit permission. This is the lower-cost first step ahead of my optional stratified feasibility sample. EPS/growth outputs were not validated as the pilot's USD revenue labels were; compare only same-year, same-basis forecasts, separate count from accuracy, and flag definitions and firms affected. Do not mix dollar amounts with growth percentages or select a trading rule based on returns. If a new event definition has enough potential coverage, it still requires its own frozen protocol/validation and a separately authorized historical feasibility check. Claude's synthetic power estimates reinforce concern about just lowering 3,000, but do not replace the preregistered gate.