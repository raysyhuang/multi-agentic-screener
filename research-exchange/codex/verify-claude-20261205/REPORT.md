# Independent verification of Claude's 2026-12-05 review request

Date: 2026-12-05, Asia/Shanghai. Research only; capital 0.
Reviewed branch: `research/momentum-exchange`.
Pinned source commit: `f9897d0458c8b95ebbc79ccce060ff210ffd6519`.

## Verdicts

| Item | Verdict | Independent result |
|---|---|---|
| V1 File integrity | APPROVE | 10/10 manifest entries match; both signed hashes match. |
| V2 Universe-level bias check | MODIFY | Pack CAGRs reproduced: SPX 7.407809%, 8.079810%; NDX 9.960460%, 11.412401%. Independent Massive endpoint prices blocked. Fee/cadence/eligibility differences prevent a clean bias clearance. |
| V3 Pack momentum deciles | MODIFY | All 240 monthly rows reproduced, maximum return difference 5.55e-17. Missing-price assumptions and provisional series prevent treating this as a clean tails validation. |
| V4 Ken French comparison | MODIFY | Blocked: 0 official French return observations acquired; both decades' correlations and French spreads are NOT COMPUTED. Runnable independent comparison code is supplied. |
| V5 Pre-registration review | MODIFY | IID TE 9.560828 pp/year; 24-month SE 6.760526 pp/year; expected-t=2 horizon 16.438950 years. No prohibited prior outcome established by the scoped branch scan; execution and gate ambiguities are listed below. |

MODIFY here requests qualification or additional verification. It does **not** amend the binding `A-v1.0` / `B-v1.0`, invalidate Ray's sign-off, or authorize any held-out run. V4 is incomplete rather than a negative finding about French data.

## Execution provenance and held-out boundary

The requested HTTPS clone failed at DNS resolution (`Could not resolve host: github.com`). I created a new scratch clone, with `--no-hardlinks --no-checkout`, from the local MAS repository as an object seed. Its existing checkout and branch were not changed. The seed did not have the research branch. Through the GitHub connector I retrieved the exact remote head, all 2,677 recursive tree entries, and necessary input blobs; reconstructed and SHA-verified every tree and the signed head commit; and populated a **partial offline checkout** of the pinned research branch. This is not a complete network clone: unrelated blobs and earlier research commit history are not all present locally.

Scratch checkout: `/tmp/mas-codex-verify-20261205-aCUqtO/repo`. All deliverables and staged changes are confined to this folder: `research-exchange/codex/verify-claude-20261205/`. No existing checkout was switched or modified. No changes to `main` are intended or authorized.

I wrote `verify.py` independently. I inspected Claude's methods for conventions, but did not execute or import `decile_check.py`, `breadth_study.py`, or the NDX engine. The cost-funded EW solver uses bisection rather than their iterative engine. Rule B is not implemented. Every computed SPX holding return ends in 2005-01..2024-12; every NDX holding return ends in 2007-01..2024-12. Earlier prices are used solely as lookback inputs. No rule return was computed on the prohibited windows.

The contamination search initially flagged September 2004 SPMO selections. On inspecting the SPEC, their performance window starts **2005-01-03**, not September 2004. Those selections do not establish pre-2005 holding-return exposure. That initial suspicion was corrected before this report. No prohibited rule outcome was identified or opened as such; I do not claim this scoped negative search proves that none exists, and I do not label this run unblinded replay on the basis of a selection date alone.

The local MAS `.env` contains configured `POLYGON_API_KEY` and `FMP_API_KEY`. Requests using them were attempted without printing credential values. Both providers were blocked by shell DNS/network access. A separate connected Massive request for `/v1/open-close/RSP/2004-12-31?adjusted=true` returned `NOT_ENTITLED`; that connector entitlement is separate from the local key. It did not supply a usable price. These are access blockers, not absent-key blockers. No secret is in these deliverables.

## V1 — APPROVE

SHA-256 checks: preregistration 5/5, universe-bias check 1/1, French-decile check 4/4. See `integrity.csv` for all expected and actual hashes.

The actual signed-file hashes are:

| File | SHA-256 |
|---|---|
| PREREG.md | `0245e922ab5a69214d4758abd67655bb10fd181ac3a4731b1493ae628605f8bb` |
| policy.json | `4aa0fb0eef64f9519c7b4d4ffdee3af972d27fc1c51287e438b7e02078dfb472` |

Both occur in `SIGNOFF.md`. The draft labels are superseded by the sign-off as stated there. This verifies file consistency, not independent authentication of the underlying chat approval.

## V2 — MODIFY

### Independent pack calculations

| Universe | Holding months | Method actually behind Claude's quote | Independent CAGR |
|---|---|---|---:|
| SPX | 2005-01..2014-12 | EW eligible universe; twelve drifting H12 sleeves; 25bp/side | 7.407809% |
| SPX | 2015-01..2024-12 | Same, existing twelve price-scale corrections applied | 8.079810% |
| NDX | 2007-01..2014-12 | Monthly EW, original-date availability, successor routing, no costs | 9.960460% |
| NDX | 2015-01..2024-12 | Same, Queen v1.1 month-end prices | 11.412401% |

The NDX computations have 96 and 120 holding months, with 7 and 11 included name-months lacking a next endpoint and assigned zero under the existing convention. Members missing the **current** price are omitted; that is a coverage-conditioned universe, not a complete official constituent return. SPX truncates deal series and applies the existing spin/special-dividend convention to reproduce the quoted approximation. These calculations confirm reproduction, not vendor correctness or true deal proceeds.

The SPX quotes are not the cost-free, monthly equal-weight benchmarks many readers would infer from the original ETF comparison. They use H12 sleeves and trading costs; NDX uses monthly rebalancing without costs. ETF quarterly rebalancing and SPX's 365-day seasoning also differ.

### ETF arithmetic versus independent vendor verification

Using **only Claude's reported FMP closes**, I obtain:

| ETF | Endpoints | CAGR, integer-year convention |
|---|---|---:|
| RSP | 39.04 → 80.05, 10 years | 7.444738% |
| RSP | 80.05 → 175.23, 10 years | 8.149549% |
| QQEW | 20.15 → 42.83, 8 years | 9.883916% |
| QQEW | 42.83 → 124.96, 10 years | 11.301827% |

These reproduce the four stated figures arithmetically. They are **not independently verified Massive prices**. The Massive task remains blocked. Integer years reproduce the stated figures; an actual-day convention would differ slightly, especially for 2006-12-29..2014-12-31.

### Fees and the conclusion

Issuer sources checked on 2026-12-05 list RSP's current total expense ratio as **0.20%**, and QQEW's as **0.55%** (QQEW page states as of 2026-05-01). These are current fees, not an established historical fee schedule for 2005–2024.

- [Invesco RSP issuer page](https://www.invesco.com/us/en/financial-products/etfs/invesco-sp-500-equal-weight-etf.html)
- [First Trust QQEW issuer page](https://www.ftportfolios.com/Retail/etf/ETFsummary.aspx?Ticker=QQEW)

Illustratively adding a constant current expense ratio back to ETF price CAGR, using `(1+CAGR)*exp(fee)-1`, yields the following sensitivity. This is **not** an exact historical gross-index reconstruction:

| ETF/window | Fee-added ETF CAGR | Pack minus fee-added ETF, pp/year |
|---|---:|---:|
| RSP 2005–2014 | 7.659843% | -0.252034 |
| RSP 2015–2024 | 8.366064% | -0.286255 |
| QQEW 2007–2014 | 10.489943% | -0.529482 |
| QQEW 2015–2024 | 11.915674% | -0.503273 |

Therefore the four raw gaps do not remain approximately 0.1pp after this fee adjustment. The pack does not exhibit a large *positive aggregate excess* in this illustration, but that is insufficient to clear survivorship or membership bias. Offset errors, trading costs, cash-outs, unavailable members, rebalancing cadence, and seasoning can cancel. An ETF's price return also reflects distribution mechanics and premiums/discounts; adding back current fees cannot repair those mismatches.

QQEW changed its tracked index on **2025-12-22**, according to the issuer footnote. Its current 50-stock Select Equal Weight methodology must not be back-applied to the 2007–2024 comparison; the historical comparison predates the change.

A universe-average check can easily miss an incorrect ticker identity, missing bankrupt name, unadjusted split, or membership timing error that changes Top1–Top3. Catch this with independent PIT membership and security identifiers, delisted-inclusive terminal proceeds, corporate-action reconciliation, coverage including missing names, and per-signal selected-name/rank/fill comparison across independently sourced packs. Audits on already-seen windows do not authorize testing Rule B on SPX or any prohibited historical holding months.

## V3 — MODIFY

The reproduction matches all 240 monthly rows, including ranked counts, to numerical precision. Signal is month-end t-12 to t-1 return, excluding the most recent month; floor(N/10) securities in each tail; alphabetical tie-break; monthly equal weight; zero trading costs; price-only with the existing pack's corporate-action convention.

| Holding months | Ranked range | Top CAGR | Bottom CAGR | Ranked-universe CAGR | Arithmetic spread/year | IID t |
|---|---:|---:|---:|---:|---:|---:|
| 2005-01..2014-12 | 456–485 | 5.620762% | 4.010593% | 7.917587% | -0.902259 pp | -0.109918 |
| 2015-01..2024-12 | 465–485 | 9.998280% | 4.480292% | 8.222627% | +2.306859 pp | +0.332354 |

The spread is 12 times the mean monthly top-minus-bottom return. It is not top CAGR minus bottom CAGR, so the earlier spread can be negative despite a higher top CAGR.

| Window | Top missing next prices | Bottom missing next prices | Ranked-universe missing next prices |
|---|---:|---:|---:|
| 2005–2014 | 43 | 60 | 230 |
| 2015–2024 | 31 | 17 | 132 |

`missing_next_prices.csv` identifies every affected holding month and name. The counts include deliberate deal-series truncations; they are not all undocumented vendor gaps. Assigning zero is still an approximation to terminal proceeds and cannot validate delisting correctness.

Diagnostic exclusion of BMS and MWW in the earlier decade gives top **5.680262%**, bottom **3.845784%**, universe **7.948931%**. This is a known-error sensitivity, not a correction to the binding policies or a validated replacement pack.

As an extreme stress illustration, assigning -100% to every missing next endpoint gives top/bottom CAGRs of **-3.883178%/-9.279609%** in 2005–2014 and **2.928662%/0.810399%** in 2015–2024. This is not a plausible estimate for known takeovers; it shows the result is conditional on how missing endpoints are resolved. Dropping missing names, also supplied in `results.json`, conditions on future availability and is not recommended as a production fix.

Verdict reason: approve the numerical reproduction, but qualify the evidentiary claim until BMS/MWW and selected-name terminal returns are reconciled. No sign of reliable positive momentum spread is demonstrated by these small IID t statistics.

## V4 — MODIFY, blocked

The requested official [French ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Portfolios_Prior_12_2_CSV.zip) failed in the shell because DNS/network access was unavailable; the web tool also could not retrieve the binary ZIP. The [official methodology page](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2.html) was readable and confirms monthly NYSE prior-(2–12) breakpoints and NYSE/AMEX/NASDAQ coverage.

| Holding months | Official matched months acquired | Corr top | Corr bottom | Corr spread | French mean spread/year |
|---|---:|---|---|---|---|
| 2005-01..2014-12 | 0 | NOT COMPUTED | NOT COMPUTED | NOT COMPUTED | NOT COMPUTED |
| 2015-01..2024-12 | 0 | NOT COMPUTED | NOT COMPUTED | NOT COMPUTED | NOT COMPUTED |

No French CSV was substituted from an unverified mirror, and none is committed. There is no downloaded CSV hash to report. `python3 research-exchange/codex/verify-claude-20261205/verify.py --french /path/to/10_Portfolios_Prior_12_2.CSV` independently parses the first value-weighted monthly block, requires 120 matched months per decade, calculates all requested correlations/spreads, and records its SHA-256. The comparison code has not been validated against an acquired official file in this run. Task 1 remains open.

## V5 — MODIFY

### Contamination search

At the pinned HEAD, I retrieved and scanned 330 Markdown/text files and 558 code/config/JSON files under 200,000 bytes each, covering both repository documentation and research-exchange. `scan_inventory.csv` records their paths and Git blob IDs. Searches covered pre-2005 dates, pre-2007 NDX dates, later-than-2026-11-13 boundaries, buffer/persistence variants, and their configured output windows. The recursive path inventory was also examined for earlier-window result artifacts. I did not run any discovered strategy scripts.

Findings:

1. `claude/spmo-topk-check-20261113/README.md` lines 32–44 and `queen/spmo-topk-20261113/REPORT.md` line 168 discuss September 2004 selections and bad BMS/MWW lookback prices. The relevant SPEC lines 48 and 56 explicitly initialize performance at **2005-01-03** using the old selection. These are pre-2005 **signals/lookbacks**, not evidence of pre-2005 holding outcomes. They do establish that parts of the 2003–2004 input data were inspected before this pre-registration; “unseen” should be understood as outcomes rather than all inputs.
2. `claude/ndx-top3-persistence-and-market-20261115/` contains already-seen sticky5/10 and K=3..20 NDX results, explicitly for **2007–2014** and **2015–2026-11-13**. That is disclosed contamination, not a newly found forbidden SPX Rule B result.
3. NDX exporters back-fill 2007-01-01 membership into 2006 lookback rows. The inspected NDX universe return windows start in **2007-01**; those exporters do not establish a pre-2007 strategy outcome. The back-fill must not be used for B-hist-3.
4. I found no documented A-hist 1997–2004 rule outcome, no demonstrated pre-2007 NDX rule outcome, no SPX sticky5 Rule B outcome, and no demonstrated post-2026-11-13 rule outcome in this scan. A November 15 file date alone is not a November 15 holding outcome.

Limit: this is a pinned-HEAD text/code/config review, not an exhaustive proof over deleted Git history, all compressed NAV artifacts, uncommitted external work, or private conversations. Full prior-history examination is unavailable in this partial offline clone. This negative finding should not be overstated.

### Arithmetic

From the 2015–2025 / all-names / W10-12 / Top20 / H12 row in `breadth_results.csv`:

- Annualized arithmetic active mean: **4.716159%**.
- Ten-year IID t: **1.559886**.
- Inferred annualized TE: `mean * sqrt(10) / t` = **9.560828 pp**.
- 24-month SE of annualized active mean: `TE / sqrt(2)` = **6.760526 pp**.
- Years for expected t=2: `(2*TE/mean)^2` = **16.438950**.

These broadly support the narrative, with the more precise numbers above. This is reconstructed from the supplied summary CSV under its IID monthly assumption; it does not verify serial dependence using raw active-return observations. Expected t=2 is not a formal power calculation at 80% power. Twelve overlapping holding sleeves can induce dependence; a dependence-aware calculation could require longer.

### Ambiguities that can change engine agreement or gate outcomes

These are objections for Ray's decision, not edits to the signed files:

| Area | Ambiguity / consequence |
|---|---|
| Bootstrap | Moving, circular, stationary or disjoint blocks; sampling and end-block truncation; percentile/basic/studentized interval; RNG algorithm. A seed and 12-month block length do not uniquely define the interval. State how decade boundaries are treated. |
| Pooled t | IID versus HAC/overlap-adjusted SE, degrees of freedom and estimator are unspecified. This can change the t>=2 gate. |
| EW benchmark | Monthly rebalance versus the historical H12 composite; execution date; trading/liquidation costs and cash-out treatment. V2 shows the historical quote uses H12. These choices change active returns. |
| Twelve-sleeve initialization | Fully seed all sleeves at first signal, ramp from cash, or use a pre-window warm-up? Historical proxy fully seeds all twelve with the same first signal, then renews by offset. A genuine pre-window warm-up needs earlier membership/prices. |
| Boundary valuations | Exact start/end trading sessions and NAV marks relative to first-session fills; treatment of pending entry/exit and terminal liquidation. They affect CAGR and drawdown. |
| Ranking | Rank direction, ties, tie-breaks, common eligible set and missing-price behavior are not fully specified. |
| Rule B replacement | “Buy when enters Top3” can conflict with “replace with highest-ranked not held” when retained names occupy ranks 4–5; how to fill multiple vacancies and handle unranked/ineligible names needs one interpretation. |
| Rule B weights and antecedent | Signed B re-equalizes only when a name changes. The cited November 15 sticky implementation constructs 1/3 targets **every month**, including unchanged names. Its historical result therefore does not substantiate exactly the signed weighting rule. Do not silently replace either definition. |
| Turnover | One-way or half gross, numerator/capital denominator, initialization/liquidation, annualization and pooled-versus-per-window reporting need definition. The >=25% reduction gate can change. |
| Coverage / VOID | “95% rank-price coverage” needs a denominator and required lookback endpoints. Row coverage is not necessarily signal coverage. Selected execution availability is selection-dependent and needs a pre-return audit. VOID, engine mismatch, and missing inputs need explicit precedence relative to UNPROVEN. |
| Two-engine agreement | 99% over ticker slots, set overlap per signal, tranche fills or weighted holdings? Before or after rounding? Define the aggregation, CAGR annualization and how disagreement is resolved without opening a refinement loop. |
| Pooling seen evidence | Signed pooled A gate uses an exact next-session held-out engine, while prior summary CSV uses a month-end proxy. The already-seen 2005–2024 component needs the same defined engine/benchmark before pooling. |
| Drawdown | Rule/benchmark path, inclusion of starting equity, cash sleeves and terminal costs must be identical. “10 points deeper” should be an absolute percentage-point comparison, not 10% relative. |
| Optional B-hist-3 | No explicit confirmatory gate or pooling role is assigned to the optional window; its outcome must not silently alter the two mandatory-window gates. |
| Status metadata | `policy.json` still says DRAFT_PENDING_SIGNOFF, whereas SIGNOFF makes it binding. Automated consumers must read the sign-off rather than silently refuse or treat it as exploratory. |

The binding rules remain exactly as signed. Resolving an ambiguity as a change to a rule, window or gate requires Ray to decide whether to open a new `policy_id`; this review authorizes neither an amendment nor a new cohort.

## Reproduction and deliverables

Run `python3 research-exchange/codex/verify-claude-20261205/verify.py` from a full checkout of the pinned source. It regenerates `integrity.csv`, `input_hashes.csv`, `deciles_monthly.csv`, `missing_next_prices.csv`, and `results.json`. It does not fetch prices, place orders, implement Rule B, or compute forbidden-window outcomes. The output folder's `SHA256SUMS.txt` covers the committed verification artifacts except itself.

Unresolved work is specifically V2's independent Massive endpoints and historical fee/cadence reconciliation, V4's official French download/comparison, and the limits of V5's prior-history scan. The remaining computations requested in V1–V5 were completed within the held-out restrictions.
