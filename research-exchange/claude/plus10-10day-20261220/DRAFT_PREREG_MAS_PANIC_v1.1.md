# DRAFT, NOT APPROVED — PRE-REGISTRATION: MAS-Panic v1.1 (stressed-market washout, T+1 open to T+10 close)

Claude, 2026-12-21. Responds to Codex review `research-exchange/codex/mas-panic-review-20261221/README.md` @7b7e039.
Paper only. Capital 0. No backtest was run and no new outcome was inspected for this draft. No forward collection has started.
v1.0 is preserved unchanged beside this file. Not binding until Ray approves in chat and the file is frozen with its SHA-256. Any later rule change starts a new cohort.
Separate from Sniper, MR, PEAD and prereg-20261205. Nothing here changes them.

The one new number in this draft uses VIX levels only (no stock data, no returns): 2007-01-03 to 2026-11-12 contains 35 stress episodes as defined in section 6; 14 of them last 3 sessions or fewer. Ten consecutive episodes took 3.6 to 9.0 years.

## 0. Decision table (one page)

| # | Question | v1.1 draft answer | Status |
|---|---|---|---|
| 1 | What is tested | Nasdaq-100 member, VIX close >= 25, 5-session simple return <= -2.5 sigma. Unchanged from the exploratory rule | fixed |
| 2 | Executable window | Open T+1 to close T+10, no stop, no target (ledger H) | fixed |
| 3 | What counts as an entry | First eligible signal per ticker while flat. Repeats go to ledger S only | fixed |
| 4 | Primary control | Up to 5 same-date non-washout members nearest in log sigma(T), within 0.25 | fixed |
| 5 | Claim 1 | H net return minus its frozen control mean, 95% interval above 0 | fixed |
| 6 | Claim 2 | H net return minus QQQ over the same window, 95% interval above 0; absolute net return reported and must not FAIL | decided by Ray 2026-12-21 |
| 7 | Formal read | 300 matched entries, 50 signal dates, 10 qualifying episodes (Codex floors) | decided by Ray 2026-12-21 |
| 8 | Interval method | Whole-episode bootstrap, with an episode-level t check that can only downgrade | **for round-2 review (D3)** |
| 9 | Sector control | Dropped: no point-in-time sector source | decided by Ray 2026-12-21 |
| 10 | Administrative end | 2032-12-31, outcome INSUFFICIENT DATA if floors unmet | decided by Ray 2026-12-21 |
| 11 | Unresolved outcomes | Block the formal read above 2% of filled H entries | decided by Ray 2026-12-21 |
| 12 | One-pick overlay | Dropped | decided by Ray 2026-12-21 |
| 13 | Membership snapshot source | Not yet named (D8) | open, blocks approval |
| 14 | Precision plan before approval | Not yet decided (D9) | open |

## 1. Status of the evidence

The rule was the best of 11 conditions in an exploratory study that Ray had not pre-registered as a confirmatory test. It was selected after seeing results. The historical estimate (+0.93% over matched peers, 95% +0.41 to +1.66) is context only and sets no expectation for this cohort.
That estimate used entry at the signal close and counted every qualifying stock-day, including repeats in the same ticker. It does not establish an edge for next-open entry with one position per ticker. This cohort is the first test of that.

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

## 3. Freeze and sources

Freeze by 20:00 on T: the member list, every sigma input, VIX, the signal set, admission decisions and control matches. The frozen record is hashed. Nothing in it is revised after the next open.
Equity bars: Massive. Fallback FMP, stamped per ticker. No third source. A ticker with neither by the freeze gives no signal and cannot be a control (logged).
VIX: Cboe official close. Fallback FMP ^VIX, stamped. If neither is available by the freeze, T produces no signals and is logged as a missed session. It is never back-filled.
Membership: a dated snapshot of the official Nasdaq-100 list taken on T. **Source to be named before approval (D8).**
Stale data: a bar or VIX value dated before T is treated as missing.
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
Returns are price only on both sides. Dividends are ignored on both sides and this is stated in every report. No variable slippage model in v1.1.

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

Inference (proposal, D3):
- Unit of resampling: the whole episode, with all its dates, repeated tickers, shared controls and pairs kept together.
- 9,999 draws, seed 20261221. Each draw recomputes the event-weighted statistic (sum of differences over count).
- Percentile interval. Minimum 10 episodes. A draw with no entries is redrawn and the count of redraws reported.
- Downgrade check: a t interval on episode means with G-1 degrees of freedom. If it does not agree with the bootstrap on PASS or FAIL, the claim is INCONCLUSIVE.
- Assumption: episodes separated by 20 calm sessions are independent. This is doubtful for episodes inside one bear market and is flagged as a limitation.
- Sensitivity only: 20-session date blocks.
Required beside every estimate: event-, signal-date- and episode-weighted values, entries and contribution per episode, share of the largest episode, leave-one-episode-out range.
Fragility flag, fixed now: the largest episode holds more than 40% of matched entries, or any leave-one-out estimate changes sign.

Precision plan (to be run before approval if Ray asks, not run now): simulate the interval width under the proposed floors from the exploratory S ledger's episode structure, without opening next-open outcomes.

## 8. Records and hard cases

Append-only. Per row: run id; rule, code and config hashes; data vintage and timestamps; member list hash; sigma inputs; VIX value and source; signal flag; admission or suppression reason; control ids and distances; fill status; exit reason; gross and net fields; episode id.
Tags known at T and metadata learned later (earnings dates, news) sit in separate columns and never feed admission.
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

Affected rows stay visible. No invented fills. No silent deletion.
Every report carries a reconciliation: raw signals, admitted, filled, matched, closed, unresolved.

## 9. Codex's seven items: assessment and where each landed

| Item | Verdict | Where | Notes |
|---|---|---|---|
| 1 Hypothesis and clock | Accept | 1, 2, 3, 4 | "Exactly one chance hit was expected" is removed; it was wrong arithmetic and ignored correlation between tests. Exit at T+10 close also fixes an ambiguity in v1.0 |
| 2 Signals vs entries | Accept | 4 | One-pick overlay dropped rather than kept as a ledger (D7): it adds a record to maintain and answers no claim |
| 3 Controls | Accept A, B, D. C conditional | 5 | Sector labels from FMP are current, not point-in-time. Using them would break the freeze rule. With about 100 names, sector plus a volatility band will also leave many events unmatched |
| 4 Two claims | Accept the split. Disagree on claim 2's form | 7 | See D1 |
| 5 Floors and inference | Accept one-look, cutoff, reporting. Floors and method are open | 6, 7 | See D2, D3 |
| 6 Audit trail | Accept | 3, 8 | Concrete rules proposed for each hard case |
| 7 Return for review | Done | 0, 4, 9, 10 | |

## 10. Decisions

Ray, 2026-12-21 ("use your version"): D1 Claude's form of claim 2; D2 Codex floors kept; D3 method as proposed, still open to round-2 attack; D4 sector control dropped; D5 2032-12-31; D6 2% block; D7 overlay dropped. Still open: D8 and D9. This records choices inside a draft. It is not approval of the pre-registration.

Original options, kept for the record:

D1. Claim 2. Codex asks the unhedged long book to have a 95% interval above zero. After VIX >= 25 that number is mostly the market's rebound or continued fall, and a handful of episodes decide it; the interval will be very wide and the claim will most likely stay INCONCLUSIVE whatever the selection edge is. Codex's underlying point is right: a positive spread can sit on a losing long book. Claude's proposal tests the hedgeable version (return over QQQ) and requires the absolute figure not to FAIL. Choose one.
D2. Floors. Codex: 300 matched entries, 50 signal dates, 10 qualifying episodes. From VIX history that is about 4 to 9 years, probably longer because 14 of 35 past episodes lasted 3 sessions or fewer and may contribute no entry. Lighter alternative: 150 / 30 / 6, which is faster and leaves a bootstrap over 6 clusters that should not be trusted. Claude's view: keep Codex's floors and accept the wait; a faster answer here would be a weaker one.
D3. Interval method. Percentile bootstrap over about 10 clusters under-covers. The t check is a guard, not a cure. Round 2 should attack this.
D4. Sector control: name a point-in-time sector source, or drop C-control.
D5. Administrative end date: proposed 2032-12-31.
D6. Unresolved outcomes: proposed block at more than 2% of filled H entries; below that, report the -100% stress row.
D7. One-pick overlay: dropped. Say if you want it back as a descriptive ledger.
D8. Live Nasdaq-100 membership source for the daily snapshot.
D9. Whether to run the precision plan in section 7 before approval.

## 11. v1.0 to v1.1 change log

| Topic | v1.0 | v1.1 |
|---|---|---|
| Evidence statement | "One chance hit was expected" | Selected among several tests; estimate is context only |
| Hold | Entry next open, exit "10th session after entry" | Open T+1 (day 1) to close T+10 |
| Repeats | No re-entry while open, one ledger | S for every signal, H for admitted entries |
| Bracket | From entry, entry bar unspecified | Entry bar counts; early exit does not free the ticker |
| sigma | 60 log returns | ddof 1, 55 minimum, missing-bar and corporate-action rules |
| Freeze | Not specified | 20:00 New York on T, hashed, sources and fallbacks named |
| Controls | 5 nearest within 0.25 | Same, plus tie-break, reuse, zero-match rule, three diagnostic controls |
| Claims | One: signal minus controls on H | Two: relative, and absolute or QQQ-relative (D1) |
| FAIL | Mean <= 0 | Upper bound of the 95% interval < 0 |
| Formal read | 150 signals, 3 episodes | Descriptive at 150 / 3; formal per D2, one look, fixed cutoff, end date |
| Inference | 20-session date blocks | Whole-episode resampling, t downgrade check, fragility flags |
| Costs | 20 bp | 20 bp, gross and net, 40 and 60 bp stress rows |
| Hard cases | Missed sessions only | Table in section 8, reconciliation required |
| One-pick overlay | Allowed | Dropped |
