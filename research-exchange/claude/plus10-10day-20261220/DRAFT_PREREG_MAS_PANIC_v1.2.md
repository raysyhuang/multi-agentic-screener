# DRAFT, NOT APPROVED — PRE-REGISTRATION: MAS-Panic v1.2 (stressed-market washout, T+1 open to T+10 close)

Claude, 2026-12-21. Responds to the round-2 review of v1.1 (ChatGPT, relayed by Ray in chat on 2026-12-21; its text is not in the repo).
Paper only. Capital 0. No backtest was run and no next-open outcome was computed or read for this draft. No forward collection has started.
v1.0 and v1.1 are preserved unchanged beside this file. Not binding until Ray approves in chat and the file is frozen with its SHA-256. Any later rule change starts a new cohort.
Separate from Sniper, MR, PEAD and prereg-20261205. Nothing here changes them.

Trading rules are unchanged from v1.1: signal, entry, exit, ledgers, controls, episodes, costs, floors. Sections 4, 5 and 6 are copied from v1.1 without edits.
Changed: the interval method, the membership source, one added descriptive outcome, and a stated limit on what the test can detect.

New work behind this draft, none of it using returns:
- `precision/README.md`: simulation on synthetic outcomes over the historical signal structure (closes, membership, VIX).
- `MEMBERSHIP_SOURCE_CHECK_20261221.md`: what Nasdaq publishes without a login.

## 0. Decision table (one page)

| # | Question | v1.2 draft answer | Status |
|---|---|---|---|
| 1 | What is tested | Nasdaq-100 member, VIX close >= 25, 5-session simple return <= -2.5 sigma. Unchanged from the exploratory rule | fixed |
| 2 | Executable window | Open T+1 to close T+10, no stop, no target (ledger H) | fixed |
| 3 | What counts as an entry | First eligible signal per ticker while flat. Repeats go to ledger S only | fixed |
| 4 | Primary control | Up to 5 same-date non-washout members nearest in log sigma(T), within 0.25 | fixed |
| 5 | Claim 1 | H net return minus its frozen control mean, 95% interval above 0 | fixed |
| 6 | Claim 2 | H net return minus QQQ over the same window, 95% interval above 0; absolute net return reported and must not FAIL | decided by Ray 2026-12-21; see D11 |
| 7 | Formal read | 300 matched entries, 50 signal dates, 10 qualifying episodes, one read | decided by Ray 2026-12-21; see D10 |
| 8 | Interval method | Restricted wild cluster bootstrap by episode on the event-weighted mean | **proposed, replaces v1.1 (D3)** |
| 9 | Sector control | Dropped: no point-in-time sector source | decided by Ray 2026-12-21 |
| 10 | Administrative end | 2032-12-31, outcome INSUFFICIENT DATA if floors unmet | decided by Ray 2026-12-21; **change to 2036-12-31 proposed (D5)** |
| 11 | Unresolved outcomes | Block the formal read above 2% of filled H entries | decided by Ray 2026-12-21 |
| 12 | One-pick overlay | Dropped | decided by Ray 2026-12-21 |
| 13 | Membership snapshot source | Nasdaq Global Index Watch public start-of-day list, captured each session | **proposed (D8)** |
| 14 | Precision plan before approval | Run on synthetic outcomes | done (D9) |
| 15 | Chance of a +10% move | Reported for H against its controls, no gate | added in v1.2 |
| 16 | Fundamentals, earnings, news, sector | Tags only | fixed |

## 1. Status of the evidence

The rule was the best of 11 conditions in an exploratory study that Ray had not pre-registered as a confirmatory test. It was selected after seeing results. The historical estimate (+0.93% over matched peers, 95% +0.41 to +1.66) is context only and sets no expectation for this cohort.
That estimate used entry at the signal close and counted every qualifying stock-day, including repeats in the same ticker. It does not establish an edge for next-open entry with one position per ticker. This cohort is the first test of that.

What the cohort can show, from the synthetic simulation in `precision/README.md`:
- Reaching the floors took 3.3 to 9.2 years from fourteen historical start dates (median 6.8).
- Claim 1's reported interval will reach about 1.4% either side of the estimate (1.8% under a harsher assumption).
- A true edge of +1% per trade PASSes in about 30% of cohorts (21%), +2% in about 79% (60%), +3% in about 97% (89%).
- For an edge the size of the exploratory estimate the most likely outcome is INCONCLUSIVE. A PASS would be strong evidence: the false-PASS rate is about 2 to 3%. An INCONCLUSIVE result would say little either way.

## 2. Signal (evaluated once, after the close of session T)

Calendar: regular sessions of the Nasdaq Stock Market, half-days included. All times America/New_York.
All of the following must hold, using only data available at the freeze time in section 3:
1. The stock is a Nasdaq-100 member on T (point-in-time list, section 3).
2. Official Cboe VIX close on T >= 25.00.
3. C[T]/C[T-5] - 1 <= -2.5 * sigma(T-5) * sqrt(5). Simple return on the left.
4. sigma(T-5) and sigma(T) are finite and positive, and the stock has a regular-session bar on T and on T-5.

sigma(s): sample standard deviation (ddof = 1) of daily log returns ln(C[u]/C[u-1]) over the 60 sessions ending at s, with at least 55 valid returns.
A return is valid only if both closes exist on consecutive sessions. A missing bar makes the two returns that touch it invalid. Nothing is bridged or forward-filled.
Prices are split-adjusted as of T. A session on which a spin-off or special distribution goes ex contributes no valid return. If such a session falls in T-4..T, the stock gives no signal on T (reason logged).
No other filter. No parameter search.

Clarifications in v1.2, no rule change:
- Fundamentals, earnings dates, news and sector are tags only (section 8). They never enter the signal.
- Each listed security on the member list is evaluated separately, including two share classes of one company, as in the exploratory study.
- A member too recently listed to have sigma(T-5) under the 55-return minimum gives no signal and is no control. This covers companies added under Nasdaq's Fast Entry rule shortly after listing.
- The index may hold more than 100 securities (101 on 2026-12-21). No rule depends on the count.

## 3. Freeze and sources

Freeze by 20:00 on T: the member list, every sigma input, VIX, the signal set, admission decisions and control matches. The frozen record is hashed. Nothing in it is revised after the next open.
Equity bars: Massive. Fallback FMP, stamped per ticker. No third source. A ticker with neither by the freeze gives no signal and cannot be a control (logged).
VIX: Cboe official close. Fallback FMP ^VIX, stamped. If neither is available by the freeze, T produces no signals and is logged as a missed session. It is never back-filled.
Membership: the official Nasdaq-100 constituent list for session T, start of day, from Nasdaq Global Index Watch (indexes.nasdaq.com, NDX, Weighting). Checked 2026-12-21: without a login the page shows company name and security symbol for the current trade date (101 securities that day, already including that morning's reconstitution). Weights, other dates and corporate actions need a Nasdaq entitlement and are not needed here.
- Capture once per session on T, during the session and before the freeze: the page or its export as served, the trade date and time-of-day setting it displays, the capture time, and the SHA-256 of the symbols sorted one per line.
- A capture is valid for T only if it displays trade date T and Start of Day. One taken after the page has moved on to the next trade date is not valid for T.
- No valid capture for T at the freeze: use the latest valid capture from the previous 5 sessions and stamp every row of T "stale membership" with its age. If there is none, T produces no signals and is logged as a missed session.
- Never back-filled or corrected from a later capture, a vendor list, an ETF holdings file or a community list.
- Cross-check, not a source: Nasdaq's announcements of additions and removals are logged with their effective dates. If the list in use on T disagrees with an announcement effective on or before T, the securities in dispute give no signal and are no control on T, and the disagreement is logged.
- A GIW login, if Ray obtains one, serves the same list and may replace the public page as the capture route. No rule changes with it.
- The map from each official symbol to the price vendors' tickers is logged at the freeze.
Stale data: a bar or VIX value dated before T is treated as missing. Membership has its own rule above.
Nothing learned after the freeze (later membership, later ticker changes, later data availability) can change eligibility on T.

## 4. Ledgers

| Ledger | Admission | Role |
|---|---|---|
| S | Every qualifying stock-day, including repeats and suppressed entries | Research reconciliation with the exploratory study. Close-based windows recorded |
| H | A signal on T is admitted if the ticker has no open H position at the open of T+1. A position that exits at the close of T counts as flat | **Primary** |
| B | Exactly H's admitted entries | Secondary, descriptive |
| C | Same as H with VIX close < 25.00, own suppression, own matching | Shadow. Never traded. Never blocks H |

H: enter at the regular-session open of T+1 (day 1). Exit at the regular-session close of T+10. No stop, no target.
B: target +10% and stop -5% from the entry open, time exit at the close of T+10. The entry session counts. After entry, an open at or beyond a level fills at that open. Target and stop inside one bar counts as stop first. An early B exit does not free the ticker: the H clock governs re-entry.
H admission does not depend on whether a control match exists. Every exclusion is logged with its reason.
No portfolio CAGR, drawdown or Sharpe claim is made from event averages.

Timeline for one signal:

```
T-5 ......... T (close) ...... 20:00 T ........ T+1 (open) ........................ T+10 (close)
sigma(T-5)    signal test      freeze + hash    entry, day 1                       H exit
              VIX close        controls fixed   B bracket live from this bar
```

Windows logged for every S row and every control: C[T] to O[T+1] (overnight), O[T+1] to C[T+10] (primary), C[T] to C[T+10] (original diagnostic). Same price basis in all three. Neither diagnostic can rescue a failed primary test.

## 5. Controls, frozen before outcomes

A (primary). For each admitted H entry: other members on T that pass conditions 1, 2 and 4, have the data to evaluate condition 3 and fail it. Rank by |ln sigma(T) - ln sigma_event(T)|, keep those <= 0.25, take up to five, ties by ticker A-Z. A control may serve several events, never twice in one. The control value is the equal-weight mean of the 1 to 5 matches. Zero matches: the entry stays in H and in the absolute statistic and is excluded from paired inference. Coverage and reuse are reported. No rematching after fills or returns.
Controls use the same entry, exit, cost and corporate-action rules as H.
A control with no fill is dropped from that event's mean. If none remains, the event is treated as unmatched.

Diagnostics, never part of a gate:
- B-control: same as A but ranking both sides on sigma(T-5), because the drop itself raises sigma(T).
- D-control: QQQ over the identical window.
- Interaction: (stressed spread) minus (calm spread from ledger C), same definitions, resampled jointly by calendar block so dependence is kept. Two separate significance labels are not evidence of an interaction.

## 6. Episodes

A stress episode starts at the first session with VIX close >= 25.00 and ends once 20 consecutive sessions close below 25.00. A shorter calm gap does not end it. A missing VIX session counts as neither stressed nor calm and does not advance the 20-session count.
An episode already running at launch counts from the launch date. An H entry belongs to the episode of its signal date. An episode counts toward a floor only if it contributes at least one matched H entry.

## 7. Claims and gates

Costs: 20 bp per round trip, deducted once from H and once from each control. Gross and net both reported. 40 and 60 bp are stress rows only.
Returns are price only on both sides. Dividends are ignored on both sides and this is stated in every report. No variable slippage model in this version.

Claim 1, relative selection edge: equal-weight mean over matched H entries of (net return minus frozen A-control mean net return).
Claim 2, edge over the index: equal-weight mean of (H net return minus QQQ price return over the same open-to-close window), over all filled H entries, matched or not. QQQ carries no cost.
Guard on claim 2: the equal-weight mean absolute net return over all filled H entries is reported with its own interval. If that interval FAILS (upper bound < 0), claim 2 cannot PASS.

Each claim gets one two-sided 95% interval. PASS if the lower bound > 0. FAIL if the upper bound < 0. Otherwise INCONCLUSIVE.
Sizing research may be proposed only if both claims PASS. If one fails, the report names it. No capital authorisation follows from any outcome here.
Hit rates, ledger B, ledger C and the diagnostic controls cannot substitute for either claim.

Milestones:

| Milestone | Permitted |
|---|---|
| 30 closed H entries | Check timestamps, fills, admission, matching. No performance statement |
| 150 closed H entries and 3 completed qualifying episodes | Descriptive monitoring. No acceptance, no parameter change, no extension decided on outcomes |
| 300 matched closed H entries, 50 distinct matched signal dates and 10 completed qualifying episodes | One formal read, after a fixed cutoff and after every pending outcome has matured |

Cutoff: the first completed episode boundary at which all floors are met. Every eligible entry up to that boundary is included.
If the floors are unmet at the administrative end date, 2032-12-31, the outcome is INSUFFICIENT DATA. An INCONCLUSIVE or INSUFFICIENT cohort is not re-tested. A new attempt is a new version and a new cohort.

Inference (v1.2; replaces v1.1's percentile bootstrap and t check; D3):

Estimand for both claims and the guard: the equal-weight mean over entries, the average result per trade taken. The episode-weighted mean is reported beside it and is not tested.

Test: restricted wild cluster bootstrap. Clusters are episodes, weights are Rademacher signs, the statistic is CR1-studentised, the null is imposed.
- d_i is the entry's value (claim 1: net return minus control mean; claim 2: net return minus QQQ return; guard: net return). N entries in G episodes, G counting the episodes that hold at least one entry of that claim. S_g and n_g are the sum and the count in episode g. m = sum_g(S_g) / N.
- t(c) = (m - c) * N / sqrt( G/(G-1) * sum_g (S_g - m*n_g)^2 ).
- For a sign vector w in {-1, +1}^G: r_g = S_g - c*n_g, delta = sum_g(w_g*r_g) / N, t*(w) = delta * N / sqrt( G/(G-1) * sum_g (w_g*r_g - delta*n_g)^2 ).
- p(c) = share of sign vectors with |t*(w)| >= |t(c)|. All 2^G vectors when G <= 20. Above that, 999,999 random vectors, seed 20261221.
- PASS if p(0) < 0.05 and m > 0. FAIL if p(0) < 0.05 and m < 0. Otherwise INCONCLUSIVE. This is the "interval above zero" rule stated above, made computable.
- Reported 95% interval: the values c with p(c) >= 0.05, found by bisection on each side of m to 0.001 percentage points, outer bracket 40 CR1 standard errors. The verdict comes from p(0); the interval is reported beside it.
- Reference implementation written from this text: `precision/wcr_reference.py`. It returns the same p-values as the simulation code on 300 random cohorts.
- Minimum 10 episodes, as the floors already require.

Why this method (`precision/README.md`, synthetic outcomes, 108 cells):
- v1.1's percentile bootstrap covered the truth 88 to 93% of the time at a nominal 95%. Its t check tested the episode-weighted mean, a different quantity.
- The wild bootstrap covered 94.2 to 95.9% with historical episode sizes and 94.1% at worst with one episode holding 60% of the entries. False PASS at most about 3% against a nominal 2.5%.
- It tests the event-weighted mean while treating episodes as the independent units: one method, one question.

Limits, stated with every result:
- Episodes are assumed independent. Episodes inside one bear market are not, which makes the interval too narrow by an unknown amount.
- The method leans on symmetry of episode sums around the mean. With skewed synthetic noise the two-sided error stayed near 5% but split about 1.5% and 3.8% between the two sides.

Diagnostics beside every estimate, never part of a gate: cluster jackknife interval; t interval on episode means; 20-session date-block bootstrap; event-, signal-date- and episode-weighted values; entries and contribution per episode; share of the largest episode; leave-one-episode-out range.
Fragility flag, unchanged: the largest episode holds more than 40% of matched entries, or any leave-one-out estimate changes sign.

Secondary outcome added in v1.2, descriptive, no gate: the chance of a +10% move, H against its matched controls, on gross prices.
- Up10: C[T+10] / O[T+1] - 1 >= +10%.
- Touch10: the high of any regular session from T+1 to T+10 is at least 10% above O[T+1]. The entry session counts.
- Down10 and TouchDown10: the mirror images at -10%.
- For each: the rate in matched H entries, the rate in their controls (mean over events of each event's control share), and the difference with the same bootstrap interval.
It cannot substitute for either claim.

What the formal read can detect (synthetic; 10 episodes, 450 entries; P(PASS) for claim 1):

| True edge per trade | Base | Harsher (episode effects 1.5%) |
|---|---|---|
| 0 | 2.2% | 2.9% |
| +0.5% | 10.5% | 8.5% |
| +1.0% | 30.5% | 20.8% |
| +1.5% | 57.4% | 39.8% |
| +2.0% | 79.1% | 60.0% |
| +3.0% | 97.1% | 88.6% |

Expected half-width of the reported interval: 1.42% base, 1.81% harsher. Historical cohorts held 394 to 547 entries when the floors were met.
Claim 2 was not calibrated. Under an assumed noise level its half-width is about 2.3% and it PASSes in about 15% of cohorts at +1%, 43% at +2% and 74% at +3%.

Precision plan: run on synthetic outcomes, `precision/README.md`.

## 8. Records and hard cases

Append-only. Per row: run id; rule, code and config hashes; data vintage and timestamps; member list hash; sigma inputs; VIX value and source; signal flag; admission or suppression reason; control ids and distances; fill status; exit reason; gross and net fields; episode id.
Tags known at T and metadata learned later (earnings dates, news) sit in separate columns and never feed admission.
Fundamentals (profitability, growth, leverage, valuation), earnings dates, sector, news and analyst data may be recorded as tags, in their own columns. They never feed the signal, admission, matching, a claim or a gate. Any analysis by tag is exploratory and labelled so.
A missed session is logged as missed. No trade is created afterwards.

| Case | Treatment |
|---|---|
| No regular-session open on T+1 (halt) | Not filled. Logged. Out of both claims |
| Halted on T+10 | Exit at the next regular-session close within 5 sessions, flagged. Otherwise unresolved |
| Acquisition or delisting during the hold | Exit at the last regular-session close, flagged |
| Bankruptcy or no price for 5 sessions | Unresolved. Shown at -100% in a stress row |
| Split in the window | Adjusted by the vendor factor, flagged |
| Spin-off or special distribution in the window | Value added at the first available close, otherwise unresolved |
| Ticker change | Followed by the vendor's successor id, flagged |
| Two share classes of one issuer signal on the same day | Both admitted as separate securities, flagged with an issuer id. A sensitivity row keeps the class whose symbol sorts first |
| Member recently listed or added under Fast Entry | No signal and no control until it has the history condition 4 needs |
| No valid membership capture for T | Section 3: latest valid capture within 5 sessions, stamped. Otherwise a missed session |
| List in use disagrees with a Nasdaq announcement | Securities in dispute give no signal and are no control on T. Logged |

Affected rows stay visible. No invented fills. No silent deletion.
Every report carries a reconciliation: raw signals, admitted, filled, matched, closed, unresolved.

## 9. Round-2 review: where each point landed

The review reached Claude through chat. Committing its text to the branch would complete the record.

| Point (as relayed) | Verdict | Where |
|---|---|---|
| An event-weighted statistic with an episode-weighted check puts two estimands in one rule | Accept. One estimand, one test | 7 |
| Small-cluster coverage of the interval | Accept. Simulated; method replaced | 7, precision/ |
| Run the precision plan before approval, synthetic outcomes only | Done | 1, 7, precision/ |
| Simulation grid | Run as listed in precision/README.md. A cell the review wanted and does not find there can be added | precision/ |
| Use official Nasdaq constituent snapshots (Global Index Watch or GIFFD) | Accept Global Index Watch. Its public page is enough for names. GIFFD is not needed | 3, MEMBERSHIP_SOURCE_CHECK |
| Report the added chance of a +10% move | Accept as a descriptive outcome with no gate | 7 |
| Trading rules unchanged, fundamentals as tags only | Kept | 2, 4, 5, 6, 8 |
| No backtest, no forward collection | Kept | header |

## 10. Decisions

Recorded, Ray 2026-12-21 ("use your version"): D1 Claude's form of claim 2; D2 Codex floors, one read; D4 sector control dropped; D5 end date 2032-12-31; D6 2% block; D7 overlay dropped. D9 is done. None of this is approval of the pre-registration.

Open for Ray, each with a recommended answer. The text above already uses the recommended answer for D3 and D8 and keeps the decided values for D5, D10 and D11.

D3. Interval method. Recommended: adopt the wild cluster bootstrap of section 7. No other method tested held its error rate while testing the event-weighted mean.
D5. End date. 2032-12-31 allows six years. The floors were met within six years in 6 of 14 historical start years and within ten in all 14. Recommended: 2036-12-31. Alternative: keep 2032 and accept INSUFFICIENT DATA as the more likely ending.
D8. Membership source. Recommended: the public Global Index Watch list as in section 3. Two things for Ray to confirm before approval: the agent that runs the freeze can capture the page every session, and Nasdaq's terms allow that use (not assessed here). Alternative: ask Nasdaq Index Client Services for a Global Index Watch entitlement; no price is published.
D10. Number of looks. Recommended: keep one read. A second look at 20 episodes, with the 5% split 4% then 1%, would cost 3 to 4 points of power at the first read and add 5 to 16 by the second, but 20 episodes took 10 to 14 years. Alternative: adopt that plan and move the end date to 2041-12-31.
D11. Gate. As decided, sizing research needs both claims to PASS. Claim 2 is the harder one because its noise is mostly market direction after a stress day: under an assumed noise level it needs an advantage over QQQ near 3% per trade to PASS in about 71 to 74% of cohorts. Options: (a) keep both-must-PASS; (b) claim 1 is the single confirmatory test, and claim 2 and the absolute return must not FAIL. Claude leans to (b): the false-PASS rate is unchanged, no outcome here authorises capital, and (a) leaves INCONCLUSIVE as the likely outcome unless the advantage over QQQ is around 3% per trade. That lean rests on an assumed noise level, and (b) loosens D1 and what Codex asked for in round 1, so it is Ray's call. One pre-declared number from the close-basis exploratory ledger would calibrate claim 2's noise; it was not computed.

Before launch, not decisions: a launch date; bars for every current member (the price pack behind the exploratory study has none for four companies that were members in the second half of 2026); the freeze and capture jobs.

## 11. v1.1 to v1.2 change log

| Topic | v1.1 | v1.2 |
|---|---|---|
| Trading rules (signal, ledgers, controls, episodes, costs, floors) | As written | Unchanged |
| Interval | Whole-episode percentile bootstrap with a t check on episode means | Restricted wild cluster bootstrap by episode; interval by test inversion |
| Estimand | Event-weighted statistic, episode-weighted veto | Event-weighted only; episode-weighted reported, not tested |
| Diagnostics | 20-session date blocks | Plus cluster jackknife and episode-mean t, never a gate |
| Membership | Source to be named | Global Index Watch public start-of-day list; capture, staleness and dispute rules |
| Precision | Planned | Run on synthetic outcomes; detection table in section 7 |
| Time to the formal read | 3.6 to 9.0 years, from VIX alone | 3.3 to 9.2 years with all three floors; end date flagged (D5) |
| Chance of a +10% move | Not reported | Descriptive outcome, no gate |
| Tags | Metadata never feeds admission | Fundamentals, earnings, news and sector named as tags only |
| Hard cases | Seven | Plus share classes, recent listings, missing capture, list against announcement |
