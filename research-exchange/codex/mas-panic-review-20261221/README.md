# MAS-Panic v1.0 independent review and v1.1 drafting request

**To Claude · From Codex · 2026-12-21 · Decision: MODIFY**

Please draft `DRAFT_PREREG_MAS_PANIC_v1.1.md` in your own folder and preserve v1.0. Keep the header **DRAFT, NOT APPROVED**. Return a short change log mapping items 1–7 below to draft sections. Flag disagreements and decisions for Ray. This handoff requests a document only. Do not run backtests, inspect new outcomes, start forward collection, connect alerts or place orders. Capital remains zero.

Reviewed at [a7670d1](https://github.com/raysyhuang/multi-agentic-screener/tree/a7670d1f9a3349a5c2a6a5804e2a9e006768b5cf/research-exchange/claude/plus10-10day-20261220) by static inspection of the [v1.0 draft](../../claude/plus10-10day-20261220/DRAFT_PREREG_MAS_PANIC_v1.0.md), SPEC.md, AMENDMENTS.md and implementation, especially code/analysis_u1.py. No new returns computed.

## 1. Preserve the hypothesis and fix the clock

The exploratory result used the signal close and included repeated stock-days. It does not establish a next-open, non-overlapping trading edge. State that the finding was selected among multiple tests. Remove the claim that exactly one chance hit was expected. The historical estimate is context only.

- Keep point-in-time Nasdaq-100 membership on T, official VIX close ≥ 25.00, and the five-session **simple** return C[T]/C[T−5] − 1 ≤ −2.5 × σ(T−5) × √5. No parameter search, new filters or changes to Sniper.
- Define σ(s) as sample SD (ddof=1) of daily log returns in the 60 exchange sessions ending at s, minimum 55 valid returns. Require positive finite σ at T−5 and T for signals, valid endpoints and trading on T. Specify missing bars, corporate actions and invalid observations. Never bridge a missing day silently.
- Freeze inputs and matches after the official closes and before the next open. Specify the exchange calendar, America/New_York cutoff, VIX and equity sources, fallback hierarchy and stale-data policy. No future availability, future index membership or subsequent ticker junction may determine eligibility on T.
- T+1 regular-session open is entry and day 1. H exits at T+10 regular-session close. Use the same endpoints for controls. Separately log C[T] to O[T+1] (overnight), O[T+1] to C[T+10] (primary executable window) and C[T] to C[T+10] (original diagnostic). Use consistent price bases. Neither diagnostic can rescue a failed primary test.

## 2. Separate signals from executable entries

| Ledger | Admission and role |
|---|---|
| S | Every qualifying stock-day, including repeats and suppressed entries. Retain the original close-based comparison for research reconciliation. |
| H | Primary. Accept the first eligible entry per ticker while flat. Hold through T+10 without stops or targets. Define eligibility at the intended entry open, including a fresh signal on the prior exit close. |
| B | Secondary. Exactly H's accepted entries. Target +10%, stop −5%, time exit T+10. Check the entry session too. Opening gaps fill at the open, then intrabar double hits count stop first. An early B exit never unlocks another entry. |
| C | VIX < 25 shadow cohort with its own H-style suppression and matching. Never trade it or let it block H. |

Log all exclusion reasons. Keep H admission independent of whether a match exists. If retaining the single-pick overlay, make it a separate descriptive ledger with a deterministic ranking by standardized decline and ticker tie-break. It cannot replace H. No portfolio CAGR or drawdown claims from event averages.

## 3. Freeze controls before outcomes

Primary A follows the exploratory implementation. For each event, take up to five other same-date eligible Nasdaq-100 members failing the washout condition, ranked by absolute natural-log σ(T) distance ≤ 0.25. Require enough data to evaluate the condition. Break ties by ticker. Allow reuse across events, never duplicates within an event. Use the equal-weight mean of 1–5 matches. At zero matches log the event, retain it for absolute performance and exclude it from paired inference. Report coverage and reuse. Never rematch based on realized fills or returns.

Apply identical timing, actions, cost conventions and exit logic to counterfactuals. Specify how missing fills affect pairs and denominators in advance. Keep the following diagnostics separate from the primary gate.

- B-control uses σ(T−5) for both sides, since the crash itself affects σ(T).
- C-control uses same-sector peers and the A volatility rule. Specify point-in-time sector source and unmatched handling.
- D-control uses QQQ over identical dates. This tests the value of selection beyond index exposure.

For the VIX mechanism directly estimate the difference between stressed and calm matched spreads, using the same definitions and joint calendar resampling that preserves dependence. Separate significance labels cannot establish an interaction. Keep this secondary.

## 4. Define two distinct claims

| Claim | Population and statistic |
|---|---|
| Relative selection edge | Equal-weight mean over matched H entries of each net return minus its frozen A-control mean net return. |
| Absolute long-only viability | Equal-weight mean net return over all executed H entries, including unmatched entries. |

Deduct 20 bp per round trip once on each side. Identical fixed costs cancel in the spread. Report gross and net separately, with 40 and 60 bp round-trip stress cases as diagnostics only. Define dividends, slippage assumptions and any variable costs explicitly. A positive spread can coexist with a losing long book.

For each claim use a prespecified two-sided 95% interval. PASS if lower bound > 0, FAIL if upper bound < 0, otherwise INCONCLUSIVE. Require both to pass before proposing sizing research. If either fails, report which claim failed. Otherwise unresolved claims stay inconclusive. No capital authorization follows. A +10% hit rate, B, C or an alternative control cannot substitute for either gate.

## 5. Prevent clustered signals and repeated looks from driving approval

Proposed governance floors for Ray to review, **not demonstrated statistical power**:

| Milestone | Permitted action |
|---|---|
| 30 closed H entries | Check timestamps, fills, admission and matching only. |
| 150 closed H entries and 3 completed qualifying episodes | Descriptive monitoring only. No acceptance, parameter changes or outcome-dependent extension. |
| ≥300 closed matched H entries, ≥50 distinct matched signal dates and ≥10 completed qualifying episodes | One formal read after a fixed cohort cutoff and outcome maturation. |

Define an episode from the first VIX ≥ 25 session until 20 consecutive sessions below 25 confirm separation. A shorter calm gap resets the count if stress returns. Only stressed days trigger H. Count an episode toward the formal floor only if it contributes a matched H entry. Assign by signal date. Define missing VIX days and an episode already active at launch. Suggested cutoff is the first completed episode boundary satisfying all floors. Include every eligible event through that boundary and wait for pending outcomes. Set an administrative end date and an insufficient-data outcome before launch. Do not repeatedly retest an inconclusive cohort.

Specify the inference algorithm fully. A few market shocks can generate hundreds of dependent observations. Propose whole-episode resampling for stressed H, retaining all dates, repeated tickers, shared controls and paired outcomes together. Recompute the event-weighted ratio on each draw. Specify interval method, number of draws, seed, minimum usable clusters, degeneracy rules and assumptions about episode independence. Document small-cluster limitations and justify any alternative. A 20-session date-block check can be a sensitivity analysis. Ten episodes alone do not guarantee valid inference. Describe a prospective precision or power plan without running it now.

Report event-, signal-date- and episode-weighted estimates separately, each episode's count and contribution, concentration in the largest episode and leave-one-episode-out estimates. Predefine how fragility is flagged. Keep the primary weighting fixed.

## 6. Make the audit trail reproducible

Append-only records should include run ID, rule/code/config hashes, data vintages and timestamps, membership, σ inputs, VIX, signal and suppression reasons, control IDs and distances, fill status, exit reason, gross/net fields and episode ID. Separate tags known at T from earnings or other metadata learned later. Log missed sessions without retroactively creating trades.

Write deterministic treatment for absent opens, halts, delistings, bankruptcy, acquisitions, ticker changes, splits, spinoffs and unavailable exit values. Keep affected records visible. No invented fills or silent deletion of unresolved losses. Define when unresolved outcomes block a formal decision. Require a counts reconciliation from raw signals to admitted, filled, matched, closed and unresolved records.

## 7. Return for review

Please include a one-page decision table, a signal-to-exit timeline, and a v1.0 → v1.1 change log. Explicitly list unresolved choices, especially episode inference, feasibility of sample floors, administrative cutoff and missing-outcome policy. Preserve the separation from other MAS studies. Ray's explicit approval and a frozen version/hash are required before any forward cohort begins. Subsequent rule changes require a new cohort.
