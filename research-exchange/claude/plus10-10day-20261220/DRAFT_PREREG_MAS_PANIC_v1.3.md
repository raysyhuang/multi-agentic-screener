# FINAL DRAFT FOR APPROVAL, NOT APPROVED — PRE-REGISTRATION: MAS-Panic v1.3 (stressed-market washout, T+1 open to T+10 close)

Claude, 2026-12-21. Responds to the round-3 review of v1.2 at commit 6ebd0ec (ChatGPT, relayed by Ray in chat on 2026-12-21; its text is not in the repo).
Paper only. Capital 0. No backtest was run and no next-open outcome was computed or read for this draft. No forward collection has started.
v1.0, v1.1 and v1.2 are preserved unchanged beside this file. Not binding until Ray approves in chat and the file is frozen with its SHA-256 (section 12). Any later rule change starts a new cohort.
Separate from Sniper, MR, PEAD and prereg-20261205. Nothing here changes them.

Trading rules are unchanged since v1.1: signal, entry, exit, ledgers, controls, episodes, costs, floors. Sections 2, 4, 5 and 6 are copied from v1.2 without edits.
Changed in v1.3: two levels of acceptance, the end date, the membership channel as a launch precondition, and safeguards on the interval.
Approving this file would approve the design. It would not start the test: section 12 lists what must be in place first.

Work behind this draft, none of it using returns:
- `precision/README.md`: simulation on synthetic outcomes, including the interval-safeguard scan added for this version.
- `MEMBERSHIP_SOURCE_CHECK_20261221.md`: what Nasdaq publishes without a login, and what its terms say about recording it.
- `trackb/README.md`: feasibility of an independent historical replication, assessed without opening any outcome.

## 0. Decision table (one page)

| # | Question | Answer in this draft | Status |
|---|---|---|---|
| 1 | What is tested | Nasdaq-100 member, VIX close >= 25, 5-session simple return <= -2.5 sigma. Unchanged from the exploratory rule | fixed |
| 2 | Executable window | Open T+1 to close T+10, no stop, no target (ledger H) | fixed |
| 3 | What counts as an entry | First eligible signal per ticker while flat. Repeats go to ledger S only | fixed |
| 4 | Primary control | Up to 5 same-date non-washout members nearest in log sigma(T), within 0.25 | fixed |
| 5 | Claim 1 | H net return minus its frozen control mean, 95% interval above 0 | fixed |
| 6 | Claim 2 | H net return minus QQQ over the same window, 95% interval above 0; absolute net return reported and must not FAIL | decided by Ray 2026-12-21 |
| 7 | Acceptance | Level 1, scientific validation: claim 1 PASS. Level 2, investment validation: both claims PASS and the absolute return does not FAIL. Only level 2 permits proposing sizing research | round 3; **for approval** |
| 8 | Formal read | 300 matched entries, 50 signal dates, 10 qualifying episodes, one read | decided by Ray 2026-12-21; confirmed in rounds 2 and 3 |
| 9 | Interval method | Restricted wild cluster bootstrap by episode on the event-weighted mean, with a scan-first interval | agreed in round 3; **for approval** |
| 10 | Sector control | Dropped: no point-in-time sector source | decided by Ray 2026-12-21 |
| 11 | Administrative end | 2036-12-31, outcome INSUFFICIENT DATA if floors unmet | agreed in round 3; **for approval** |
| 12 | Unresolved outcomes | Block the formal read above 2% of filled H entries | decided by Ray 2026-12-21 |
| 13 | One-pick overlay | Dropped | decided by Ray 2026-12-21 |
| 14 | Membership | Official Nasdaq-100 list for session T, through a channel Ray is permitted to use | rule **for approval**; channel open, blocks launch (P1) |
| 15 | Chance of a +10% move | Reported for H against its controls, no gate | fixed |
| 16 | Fundamentals, earnings, news, sector | Tags only | fixed |
| 17 | Precision before approval | Run on synthetic outcomes | done |

## 1. Status of the evidence

The rule was the best of 11 conditions in an exploratory study that Ray had not pre-registered as a confirmatory test. It was selected after seeing results. The historical estimate (+0.93% over matched peers, 95% +0.41 to +1.66) is context only and sets no expectation for this cohort.
That estimate used entry at the signal close and counted every qualifying stock-day, including repeats in the same ticker. It does not establish an edge for next-open entry with one position per ticker. This cohort is the first test of that.

What the cohort can show, from the synthetic simulation in `precision/README.md`:
- Reaching the floors took 3.3 to 9.2 years from fourteen historical start dates (median 6.8).
- Claim 1's reported interval will reach about 1.4% either side of the estimate (1.8% under a harsher assumption).
- A true edge of +1% per trade PASSes in about 30% of cohorts (21%), +2% in about 79% (60%), +3% in about 97% (89%).
- For an edge the size of the exploratory estimate the most likely outcome is INCONCLUSIVE. A PASS would be strong evidence: the false-PASS rate is about 2 to 3%. An INCONCLUSIVE result would say little either way.

A faster check on untouched history is assessed in `trackb/README.md`. It is a separate study and changes nothing here.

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
Membership: the official Nasdaq-100 constituent list for session T, start of day, obtained through a channel Ray is permitted to use for this purpose.
Nasdaq's published terms bar capturing data from its services by any process, automated or manual, without written permission. The public Global Index Watch page seen on 2026-12-21 shows the right list, but being able to open it is not permission to record it every day. See `MEMBERSHIP_SOURCE_CHECK_20261221.md`.
One of these channels is named in the launch record (section 12), with the evidence that it may be used:
- (a) a Nasdaq entitlement to Global Index Watch or GIFFD;
- (b) the public Global Index Watch page, with written confirmation from Nasdaq that this internal research use is allowed;
- (c) a licensed vendor that supplies Nasdaq-100 membership for each session, point in time.
Rules for whichever channel is named:
- Capture once per session on T, during the session and before the freeze: the list as served, the session it applies to, the capture time, and the SHA-256 of the symbols sorted one per line.
- A capture is valid for T only if it states the membership for session T. One that already shows a later session is not valid for T.
- No valid capture for T at the freeze: use the latest valid capture from the previous 5 sessions and stamp every row of T "stale membership" with its age. If there is none, T produces no signals and is logged as a missed session.
- Never back-filled or corrected from a later capture or from another source.
- Cross-check, not a source: Nasdaq's public announcements of additions and removals are logged with their effective dates. If the list in use on T disagrees with an announcement effective on or before T, the securities in dispute give no signal and are no control on T, and the disagreement is logged.
- The launch record may name one fallback channel that is also permitted. The order is fixed at launch. Any other change of channel is a rule change and starts a new cohort.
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

Acceptance, two levels (v1.3):

| Level | Requirement | Meaning | Permits |
|---|---|---|---|
| 1. Scientific validation | Claim 1 PASS | Evidence that washout names beat volatility-matched peers in stressed markets | Stating that result and proposing further research. Not sizing research |
| 2. Investment validation | Claim 1 PASS, claim 2 PASS, and the absolute-return guard does not FAIL | Evidence that the long book also beat QQQ over the same windows | Proposing sizing research |

Claim 1 FAIL: the rule is rejected for this cohort, whatever claim 2 shows. Claim 1 PASS with claim 2 FAIL or the guard FAIL: level 1 stands and the report says investment validation failed. Anything else: INCONCLUSIVE.
The report always states the result of each claim and of the guard. No capital authorisation follows from any outcome here.
Hit rates, ledger B, ledger C and the diagnostic controls cannot substitute for either claim.

Milestones:

| Milestone | Permitted |
|---|---|
| 30 closed H entries | Check timestamps, fills, admission, matching. No performance statement |
| 150 closed H entries and 3 completed qualifying episodes | Descriptive monitoring. No acceptance, no parameter change, no extension decided on outcomes |
| 300 matched closed H entries, 50 distinct matched signal dates and 10 completed qualifying episodes | One formal read, after a fixed cutoff and after every pending outcome has matured |

Cutoff: the first completed episode boundary at which all floors are met. Every eligible entry up to that boundary is included.
If the floors are unmet at the administrative end date, 2036-12-31, the outcome is INSUFFICIENT DATA. An INCONCLUSIVE or INSUFFICIENT cohort is not re-tested. A new attempt is a new version and a new cohort.

Inference (method as in v1.2; interval safeguards added in v1.3):

Estimand for both claims and the guard: the equal-weight mean over entries, the average result per trade taken. The episode-weighted mean is reported beside it and is not tested.

Test: restricted wild cluster bootstrap. Clusters are episodes, weights are Rademacher signs, the statistic is CR1-studentised, the null is imposed.
- d_i is the entry's value (claim 1: net return minus control mean; claim 2: net return minus QQQ return; guard: net return). N entries in G episodes, G counting the episodes that hold at least one entry of that claim. S_g and n_g are the sum and the count in episode g. m = sum_g(S_g) / N.
- t(c) = (m - c) * N / sqrt( G/(G-1) * sum_g (S_g - m*n_g)^2 ).
- For a sign vector w in {-1, +1}^G: r_g = S_g - c*n_g, delta = sum_g(w_g*r_g) / N, t*(w) = delta * N / sqrt( G/(G-1) * sum_g (w_g*r_g - delta*n_g)^2 ).
- p(c) = share of sign vectors with |t*(w)| >= |t(c)|. All 2^G vectors when G <= 20. Above that, 999,999 random vectors, seed 20261221.
- Minimum 10 episodes, as the floors already require.

Interval and verdict:
1. Scan. se = sqrt( G/(G-1) * sum_g (S_g - m*n_g)^2 ) / N. Evaluate p(c) at c = m + k * 0.1 * se for k = -400 to 400. A value is accepted if p(c) >= 0.05.
2. Bracketing. Both ends of the scan must be rejected. If one is accepted, the reach doubles at the same step (80, 160, 320, 640 standard errors) until both are rejected. An end still accepted at 640 is reported as unbounded.
3. Interval. The reported 95% interval is the hull of the accepted values: from the lowest to the highest accepted grid value, each end refined by bisection against its rejected neighbour to 1e-7 standard errors.
4. Connectedness. If a rejected grid value lies between accepted ones, the result is flagged "disconnected" and every accepted stretch is listed. The hull is still the reported interval.
5. Verdict. PASS if the interval's lower end is above 0. FAIL if its upper end is below 0. Otherwise INCONCLUSIVE. An unbounded end supports neither.
This is the rule stated above ("interval above zero") made computable. It agrees with "p(0) < 0.05 and the sign of m" whenever the accepted values form one stretch. When they do not, it can only be stricter: it may return INCONCLUSIVE where that reading would pass or fail, never the reverse.
Reference implementation written from this text: `precision/wcr_reference.py`. Scan in C: `precision/wcr_scan.c`. The two agree.

Why the safeguards (`precision/README.md`, 108,000 synthetic cohorts):
- At the expected shape (10 episodes, historical sizes) the scan always ended in rejection, the accepted values broke into separate stretches in 41 of 18,000 cohorts, and the verdict changed in 3. Every change moved toward INCONCLUSIVE.
- With one episode holding 80% of the entries and three episodes holding one entry each, the accepted values were not one stretch in 58% of cohorts.
- With six episodes the accepted values could run past 40 standard errors. With ten, in 54,000 cohorts of three shapes, they never did.

Why this method (`precision/README.md`, synthetic outcomes, 108 cells):
- v1.1's percentile bootstrap covered the truth 88 to 93% of the time at a nominal 95%. Its t check tested the episode-weighted mean, a different quantity.
- The wild bootstrap covered 94.2 to 95.9% with historical episode sizes and 94.1% at worst with one episode holding 60% of the entries. False PASS at most about 3% against a nominal 2.5%.
- It tests the event-weighted mean while treating episodes as the independent units: one method, one question.

Limits, stated with every result:
- Episodes are assumed independent. Episodes inside one bear market are not, which makes the interval too narrow by an unknown amount.
- Symmetry. With left-skewed synthetic noise the false-PASS rate was 3.8 to 3.9% against a nominal 2.5%; with right-skewed noise it was about 1.5% and the false-FAIL rate rose instead. Real differences may be skewed.
- The scan is a grid. A rejected stretch narrower than 0.1 standard errors inside the interval would not be seen.
- Every power and coverage figure in this file comes from synthetic outcomes.

Diagnostics beside every estimate, never part of a gate: cluster jackknife interval; t interval on episode means; 20-session date-block bootstrap; event-, signal-date- and episode-weighted values; entries and contribution per episode; share of the largest episode; leave-one-episode-out range.
Fragility flag, unchanged: the largest episode holds more than 40% of matched entries, or any leave-one-out estimate changes sign.

Secondary outcome, descriptive, no gate: the chance of a +10% move, H against its matched controls, on gross prices.
- Up10: C[T+10] / O[T+1] - 1 >= +10%.
- Touch10: the high of any regular session from T+1 to T+10 is at least 10% above O[T+1]. The entry session counts.
- Down10 and TouchDown10: the mirror images at -10%.
- For each: the rate in matched H entries, the rate in their controls (mean over events of each event's control share), and the difference with the same interval method.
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
Claim 2 was not calibrated. Under an assumed noise level its half-width is about 2.3% and it PASSes in about 15% of cohorts at +1%, 43% at +2% and 74% at +3%. Level 2 is therefore much harder to reach than level 1, by design.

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
| A VIX value published on a day the Nasdaq Stock Market is closed | Ignored. Not a session: neither stressed nor calm, and it does not advance the 20-session count |

Affected rows stay visible. No invented fills. No silent deletion.
Every report carries a reconciliation: raw signals, admitted, filled, matched, closed, unresolved.

## 9. Review trail

| Round | Reviewer | Reviewed | Outcome |
|---|---|---|---|
| 1 | Codex | v1.0 | MODIFY, seven items. Answered in v1.1, section 9 |
| 2 | ChatGPT | v1.1 | MODIFY. Answered in v1.2, section 9 |
| 3 | ChatGPT | v1.2 at 6ebd0ec | Approve the design subject to two amendments; do not approve execution yet. Answered here |

Rounds 2 and 3 reached Claude through chat. Committing their text to the branch would complete the record.

Round-3 points and where each landed:

| Point (as relayed) | Verdict | Where |
|---|---|---|
| Adopt the wild cluster bootstrap | Agreed | 7 |
| End date 2036-12-31 | Agreed | 7 |
| One formal read | Agreed | 7 |
| Keep both-must-PASS for sizing research and add a scientific-validation level | Accept. Claude's relaxed gate (v1.2, D11 option b) is withdrawn. The review's example is right: that gate could send a rule to sizing research while its long book lost money and trailed QQQ, and claim 1's false-PASS rate puts no bound on that | 7 |
| Check the interval for disconnected accepted regions and failed bracketing | Accept. Tested on 108,000 synthetic cohorts; scan-first interval adopted | 7, precision/ |
| Keep the documented limits: correlated episodes, left-skew false PASS of 3.8 to 3.9% | Kept and stated in full | 7 |
| Nasdaq's terms restrict capturing data; resolve permission before execution | Confirmed by reading the terms. Recording the public page is no longer proposed without written permission. Launch precondition P1 | 3, 12, MEMBERSHIP_SOURCE_CHECK |
| Trading rules unchanged; no backtest; no forward collection | Kept | 2, 4, 5, 6, header |
| Separate feasibility assessment for independent historical replication, no outcomes inspected | Done | trackb/README.md |

## 10. What Ray is asked to approve

Approving this file approves the design in sections 2 to 8. The items that are new or changed since his decisions of 2026-12-21:

A1. Acceptance in two levels (section 7).
A2. Wild cluster bootstrap by episode, with the scan-first interval (section 7).
A3. One formal read at 300 / 50 / 10 (section 7), as already decided.
A4. Administrative end 2036-12-31 (section 7), replacing 2032-12-31.
A5. The membership rule, with the channel left to the launch record (section 3).

Unchanged from his decisions of 2026-12-21: claim 2's form, the floors, no sector control, the 2% block on unresolved outcomes, no one-pick overlay.
Claude and the round-3 reviewer agree on A1 to A5. No design question is left open between them.

Approval does not start the test. Launch needs section 12, and P1 is not yet met.

## 11. v1.2 to v1.3 change log

| Topic | v1.2 | v1.3 |
|---|---|---|
| Trading rules (signal, ledgers, controls, episodes, costs, floors) | As written | Unchanged |
| Acceptance | Both claims PASS before sizing research; relaxed gate offered as an option | Two levels: claim 1 PASS is scientific validation; both PASS with the guard is investment validation. Relaxed gate withdrawn |
| End date | 2032-12-31, change to 2036 proposed | 2036-12-31 |
| Looks | One read, two-look plan offered as an option | One read |
| Interval | Bisection from the estimate outward | Scan first, check bracketing and connectedness, report the hull, read the verdict from it |
| Limits | Symmetry described as an uneven split | Left-skew false PASS of 3.8 to 3.9% stated; grid resolution stated |
| Membership | Public Global Index Watch page, permission "to confirm" | Any permitted channel; permission is a launch precondition; fallback order fixed at launch |
| VIX on market holidays | Not mentioned | Ignored (hard case) |
| Approval | Described in the header | Section 12: sign-off, launch record, preconditions |

## 12. Approval and launch

Approval. Ray states approval in chat. It is recorded in `SIGNOFF.md` beside this file with the date, the commit and the SHA-256 of this file. This file is not edited afterwards; its "NOT APPROVED" title is superseded by the sign-off, as was done for prereg-20261205.

Launch. The cohort starts only when `LAUNCH.md` is committed with its own SHA-256, recording:

P1. The membership channel, with the evidence that it may be used (the entitlement, Nasdaq's written confirmation, or the vendor licence), and at most one fallback channel in fixed order.
P2. Price coverage: a bar from Massive or FMP for every current member on a named check date. The pack behind the exploratory study had none for four companies that were members in the second half of 2026.
P3. A dry run: the freeze job run on 5 sessions with outcomes switched off, giving identical hashes when rerun from the same inputs.
P4. The launch date: the first session after `LAUNCH.md` is committed. Nothing before it enters any ledger.

Until launch: no forward collection, no backtest of next-open outcomes, capital 0.
After launch: any change to sections 2 to 8 is a new version and a new cohort.
