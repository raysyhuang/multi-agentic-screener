# PRE-REGISTRATION DRAFT: do stocks keep rising after a company raises its own guidance? (G-v1.5)

Claude, 2026-12-27. Replaces the unapproved G-v1.0 (`PREREG.md`), G-v1.1 to G-v1.4, all kept unchanged. What changed: sections 12 to 16. **Final draft.** Research only, capital 0, not investment advice.
**Where `policy_v1.5.json` and this text differ, this text governs.**
**Status: DRAFT. Not binding until Ray approves (section 11). No filing downloaded, no guidance extracted, no return computed.**
After approval, any change to a rule, window or gate is a new `policy_id` and a new test.

## 1. One page

| Question | Answer |
|---|---|
| Idea | A company that raises its own full-year revenue forecast has told the market something new. Prices may absorb it slowly |
| Who loses to us, and why | Holders and analysts who anchor on the old forecast and the reported quarter, and under-weight the new forecast |
| Signal | New full-year revenue guidance midpoint at least 1% above the company's previous one for the same fiscal year |
| Source | Earnings press releases filed with the SEC on Form 8-K, Item 2.02. Free, timestamped, never revised in place |
| Entry | Next open after the market has had one full session to react |
| One claim | CNE: hold until the market has reacted to the NEXT earnings release, at most 75 sessions |
| Shown beside it | C10: the same trades sold after 10 sessions. Described only, no pass or fail |
| Must | Make money after costs, AND beat companies that kept their guidance unchanged, AND beat SPY over the same days |
| First read | Releases from 2017-01 to 2023-08, so every trade is closed before 2024. Read once |
| Locked | 2024-01 to 2026-09. Opened only if the first read passes |
| Most likely result | FAIL or UNPROVEN. Every earnings idea tested in MAS so far has ended there |

Why the longer hold is the only claim. One study of guidance bundled with earnings finds about 2 points of drift between the release and the next one,
roughly half of it arriving AT the next earnings release (European Accounting Review 27(1), 2018, 105-128; abstract only, which gives neither the
sample period nor whether that is a long-only figure). So little of it should land in the first ten sessions. Testing
both formally would cost the longer hold part of its error budget. Codex's review showed the odds alone do not favour either hold; the reasons are the paper's
timing and Ray's choice. Ray said on 2026-12-27 that he would hold up to 75 sessions. Codex accepts this. **It makes the test one of medium-term investing:
a pass would say nothing about a 10-session trade.**

## 2. What has been seen already

- 2025-2026 post-earnings returns of about 3,400 names, split by EPS and revenue surprise (Codex, 2026-12-27).
- S&P 500 and broad-universe PEAD studies on 2023-2026 (MAS registry, R-2026-07-pead and R-2026-09-h1).
- Nobody on this project has seen returns split by guidance. R-2026-07-guidance-pead was blocked for lack of data.

So the price history is not untouched, but the split is new. The locked window is a real second look, not a pristine one.

## 3. Universe, fixed at the close before the release

US-listed common stock (no funds, units, warrants, preferreds; ADRs excluded, they file 6-K).
As-traded close >= $5 and mean 20-session dollar volume >= $5m, both from bars ending before the acceptance time.
Prices: the Polygon grouped daily archive from 2016-03, which holds every listed name on each day including those later delisted.
As-traded price = adjusted price with later splits undone. A $5 floor on adjusted prices is look-ahead (R-2026-09-price-screen-lookahead).
**Denominator, fixed before any filing is searched.** One row per company and calendar quarter in which the company meets the price and volume floors before
at least one session, so every possible event has a row. Each row ends as exactly one of: linked with a release, linked without a release, ambiguous link, no link. All four are
reported by year, and again for names that later stopped trading. Rows without a release stay in the denominator.
**Identity.** Ticker, share class and CIK must hold for that date: the vendor's dated reference records, checked against the ticker and name printed on the
company's own filings. Today's SEC ticker list may not be used to link history. The vendor's dated records have been found contaminated before
(MAS branch fix/pit-live-reference-contaminated), so 200 names that later disappeared are checked by hand; at least 190 must be right. If 95% cannot be linked, STOP: do not
narrow the test to companies that still exist.
Company identity is the SEC CIK. The ticker is the one in use on that date, not today's. With two share classes, the one with the higher
20-session dollar volume before the release is used.

## 4. Extracting the guidance

1. For each CIK, list 8-K and 8-K/A filings with Item 2.02. Keep the acceptance time, accession number and every EX-99 exhibit.
   The first filing per fiscal quarter is the event. An amendment never creates or changes one.
   Also list 8-Ks with Item 7.01 or 8.01 that carry an EX-99 exhibit. They never create an event, but they can move the previous
   guidance: without them, a raise already announced between quarters would be counted as new.
   If ANY release from this step, Item 2.02 included, that falls between the previous usable guidance and the event changes or mentions full-year revenue
   guidance without a usable number ("now expects the high end", "now expects 8% growth"), the event is class NONE, because we cannot tell what is new.
2. A keyword filter finds passages about outlook, guidance, forecast, expectations or a fiscal year. Only those go to the model.
3. A language model fills the schema in `extraction_schema_v1.5.json`. **It copies; it does not judge.** It is never asked whether news is good,
   what the stock did, or what will happen, and gets no price, date-of-run or ticker context beyond the passage.
   Reason: a model may remember what happened to well-known stocks, and any opinion could leak the outcome.
4. Every number must appear literally in the quoted passage, and the quote literally in the exhibit. Otherwise the record is rejected.
   Separate quotes are required for the new range, for the previous range if the release restates it, for a deal attribution, and for EPS guidance.
   Units and scale are checked in code, and all changes are computed in exact decimals, not floating point.
   The model must label whose number it is: company guidance, a reported result, or analyst consensus. Only company guidance is used.
5. Model: `claude-haiku-5-5` through the Batch API, one fixed prompt, `effort` low, at most 1,200 output tokens including any thinking. This model does not accept a
   temperature setting, so a second run may differ: raw output is stored, and nothing is extracted twice after the freeze. A cut-off answer is a rejected record.
   All records are frozen and hashed BEFORE being joined to any price. The prompt is tuned on 2016 releases only. The locked years are extracted once, with the frozen prompt.

Same-company comparison, done in code, never by the model:
- Fiscal year = the fiscal-year END DATE, worked out in code from the label and the company's fiscal calendar on file, not from the label alone.
- If the release restates its previous range and that differs from ours by more than 0.2 points of change, the event is class NONE and logged.
- Previous guidance = the most recent earlier release of the same CIK from step 1, at most 200 days old, giving full-year revenue for the SAME fiscal year,
  same currency and same basis. The schema's five bases (gaap, non_gaap, organic, constant_currency, unstated) are never mixed. "Unstated" matches only "unstated".
- Midpoint of a range. A single "about X" is its own midpoint. "At least X", "up to X" and growth rates without a dollar figure are not used.
- change = new midpoint / old midpoint - 1.

| Class | Rule |
|---|---|
| RAISE | change >= +1.0%, and full-year EPS guidance on the same basis was not found to be cut. If there is no comparable EPS guidance the event stays in, flagged EPS_UNKNOWN, and is also reported separately |
| HOLD | absolute change < 1.0% |
| CUT | change <= -1.0% |
| MIXED | revenue raised, EPS cut |
| DEAL | the passage attributes the change to an acquisition, disposal or accounting change. Excluded from every class above |
| NONE | no usable pair. This includes the first guidance for a new year and guidance given only on the call |

**Pilot and spending cap.** Before the full run, a pilot of 300 releases, all dated 2016 so that no test-window release is used to tune the prompt.
It reports accuracy, tokens per release and the projected total cost. The full run starts only if the projection is at or below the cap.
- It also runs 50 of the releases twice. If the class differs in more than 2 of them, or more than 1% of answers are cut off: STOP.
- Pilot cap: $5. Total cap, pilot included: **$50**. Before each batch is sent, its WORST case (full input, 1,200 output tokens, one retry for failures) plus everything
  already spent or in flight must fit under the cap; otherwise it is not sent. If any batch cannot be sent under the cap: STOP. No partial extraction is used. Raising the cap needs Ray, in chat.
  A prompt over 100,000 tokens costs more per token and is rejected.
- At the batch prices published on 2026-12-27 ($0.05 in, $0.25 out per million tokens), 100,000 passages of 2,000 tokens cost $20 at 400 output tokens and $40 at the
  1,200 ceiling. The number of passages is a guess; measuring it, thinking tokens included, is the pilot's job.
- If the pilot fails its accuracy checks, a stronger model needs a new version of this document, not a quiet swap.

## 5. Trade

T = the time EDGAR made the release public, New York. A recorded dissemination time is used where
one exists. Otherwise it is the acceptance time, except that a filing accepted after 17:30 counts as public at 06:00 on the next SEC business day (the SEC's
calendar has federal holidays on which the exchange is open; both calendars are used). Both times are stored.
Reaction session R = the first regular session that OPENS at least 5 minutes after T, so R is always a full session. A release at 07:00 has R that same
day. One at 11:00, or at exactly the close, has R the next session. Half-days count as sessions. All times are converted with the New York time zone,
daylight saving included.
Entry: open of the session after R. The reaction is never earned, and the close of R is never used as a fill.

- CNE exit (the claim): close of the reaction session of the company's next EVENT (first Item 2.02 filing of a later fiscal quarter), or the 75th session if earlier.
- C10 exit (described): close of the tenth session, entry session counting as one.

Costs, round trip, by the stock's dollar-volume third that day: 20 / 40 / 80 bp (high to low). Stress: doubled.
The 20 bp is the usual MAS assumption; 40 and 80 are judgements, not measurements.
No stop and no target. No open on the entry session: not filled, counted. Every missing price is put in one class, for events and peers alike:

| Case | Treatment |
|---|---|
| Bought for cash or shares, terms documented, closed by the cutoff | Paid the documented terms on the closing date |
| Trading halt, resumed by the cutoff | First open after it resumes |
| Delisted, no documented payout | Last trade less 30% (NYSE, NYSE American) or less 55% (Nasdaq). Also shown at -100% |
| Hole in the vendor's data | Looked up in a second vendor, stamped. If still missing: unresolved |
| Still halted, or a deal not closed, at the cutoff | An announced cash or share offer: last trade before the cutoff. Otherwise: as delisted, no payout |

**Cutoff: Stage 1 may use no price, payout or news dated after 2023-12-29, even to settle an open position.** Its data file must end there. Stage 2's cutoff is the last
bar in its frozen file. Every case settled by this rule is counted and listed.
The 30% and 55% are conventions from academic work on delisting returns, from memory; the builder confirms the citations before the freeze.
Unresolved above 1% of filled events: STOP before reading any result. At or below 1%: left out of the means, counted and listed, and the table is repeated with
them at -100%. Nothing is dropped silently.

## 6. Benchmarks

**Matched peers (gate).** Up to 5 other companies, one security each, whose class is HOLD: they gave guidance and left it unchanged. Same dollar-volume third, nearest by
z-scored distance on (20-session volatility before the release, reaction-day return), each within 0.5 standard deviations.
Reaction return = last regular close before T to the close of R, for events and peers alike, so a release during the day keeps its first jump.
Same entry date, exit date and cost rule as the event. This asks: does the raise tell us more than the price jump already did?

| Design | Peers' reaction session | Used when |
|---|---|---|
| 1 | Exactly R | at least 70% of RAISE events have a peer |
| 2 | R; if none, R-1; if none, R-2; if none, R-3 | Design 1 falls short, and this one reaches 70% |
| none | | Design 2 falls short: STOP |

The choice is made once, in Stage 0, from coverage alone. A peer from an earlier day has already had days to drift, which could create or hide an edge, so under Design 2 gate 7
applies. 70% replaces the earlier 85%, which was set for a much looser peer group; the report compares matched and unmatched raises on size, volatility and reaction.
A peer that published new guidance after its own release and before the entry open is not used. Thirds are cut on the whole universe at the close of R from pre-release dollar volume.
Standard deviations come from the whole eligible pool after the same-third filter; if one is zero or missing, the event has no peer. Ties go to the lower CIK. The list is
frozen at the close of R. After that a peer can only be REMOVED, and only for a documented guidance release before the entry open; it is not replaced and the rest are not
re-ranked. Coverage and outcomes both use the list after removals. No entry-day price is read to decide this. A peer whose later price is missing follows the table in section 5 and is never replaced. An event with no peer counts in D0 and D2, not in D1.
A HOLD company whose full-year EPS guidance was found to be cut or raised is not a peer. EPS_UNKNOWN peers are allowed and counted.
Companies in class NONE are not peers: some of them simply gave guidance we could not read. A version that adds them is described, not gated.
**SPY (gate).** Same open-to-close window. **IWM (reported).** Same window.
Price only on all sides, so this is not complete profit and loss. The same table with cash dividends added on both sides is reported beside it.
Costs are assumptions. If the data plan includes quotes, Stage 0 measures opening spreads on 2016 releases; a tier found too cheap is raised, never lowered, before Stage 1.

## 7. Stage 0: can the data support the test?

Prices up to and including the close of R may be used here, for the universe, the dollar-volume thirds and the matching. **No price from the
entry open onward may be read or joined.** The builder's Stage 0 file must not contain one.

| Check | Needed |
|---|---|
| Universe company-quarters linked to a CIK | >= 95%, reported by year, delisted names shown separately |
| Linked company-quarters with an Item 2.02 release found | reported by year; a fall below 80% in any year stops the test |
| Hand audit A: 150 releases the pipeline calls RAISE, drawn at random | >= 95% are truly RAISE, and the change is right to within 0.2 points in >= 95% |
| Hand audit B: random releases that passed the keyword filter, at least 150 and extended until 40 true RAISEs are found | at most 10% of the true RAISEs were missed; revenue range right in >= 95% |
| Hand audit C: 60 hard cases (consensus quoted beside guidance, growth-only, organic, non-calendar years, amended releases, quarter beside full year) | at most 3 wrongly called RAISE |
| Of 100 releases the keyword filter dropped | at most 3 contain usable full-year revenue guidance |
| RAISE events in the Stage 1 window | >= 3,000, across >= 72 of 80 months |
| Hand audit D: 40 releases whose change is between 0.8% and 1.2% | class right in >= 38 |
| RAISE events with at least one peer | >= 70%, by the design rule in section 6 |

Audits A and B are spread across years and sectors, with results shown for each. Any miss: STOP and report. One repair of the extraction prompt is allowed, tuned on 2016 releases only, then NEW audits A to D on fresh releases. Audits draw from 2016 to 2023-08, never from the locked years. Thresholds do not move.
Labels are made without seeing the pipeline's answer, by an agent other than the extraction model, and Ray checks 30 of them.

## 8. Stage 1: one read, R from 2017-01-01 to 2023-08-31

The window stops in August so that the longest hold (75 sessions) ends in December 2023. Stage 1 never touches a locked price.

Over RAISE events: D0 = net return. D1 = net return minus mean peer net return. D2 = net return minus SPY return.
Peers pay the same cost as the event, so costs cancel in D1. **Costs can fail D0 and D2, not D1.**
Interval: 95%, resampling whole calendar months of R in blocks of 3, 10,000 draws, seed 20261227.

**PASS** needs all of these:
1. D1 interval above zero.
2. D2 interval above zero.
3. D1 mean at least +1.50%.
4. D0, D1 and D2 means positive in both 2017-2019 and 2020-2023-08.
5. D1 mean still positive after removing the ten companies that contributed most.
6. D0 and D2 means still positive at doubled costs.
7. Under peer Design 2 only: D1 mean positive among events matched on exactly R, with their count shown.

Gates 4 and 6 stop a pass on a trade that loses money while everything else loses more. The D0 interval is always printed. **The word "profitable" may be used only if that
interval is above zero**; a rising market can lift D0 without any signal.

**FAIL**: D0, D1 or D2 mean <= 0. **UNPROVEN**: anything else. UNPROVEN closes the claim; it is not retuned.
C10 is reported in the same table with no verdict attached. A good C10 number cannot rescue CNE or start a new claim on this data.

## 9. Stage 2: the locked window, 2024-01 to 2026-09

Opened only if Stage 1 passes, with nothing changed. Events need a complete exit by the last available bar. Needs at least 800 RAISE events across 24 months;
fewer is INSUFFICIENT, not a pass.
**REPLICATED** if D0, D1 and D2 means are all positive, D0 and D2 also at doubled costs, D1 is at least half its Stage 1 value, and the Stage 1 + 2 pooled 95% intervals of D1 and D2 are above zero.
Otherwise **NOT REPLICATED**, and the idea closes.
The pooled interval leans on Stage 1, so this is replication evidence, not an independent confirmation. Stage 2's own interval is printed beside it: with 33
months it is roughly 1.4 points either side, too wide to settle anything alone.

If REPLICATED, the next document is a separate pre-registration of a portfolio, because an average trade is not a return anyone can earn when most
signals arrive in the same few weeks. It must fix: ten slots of 10%, how ties are chosen, cash limits, one position per company, costs, daily marking,
and SPY and QQQ at matching exposure. After that, a forward paper ledger. No capital and no automation at any step without Ray.

## 10. What it can detect, and what is only described

Noise is scaled from Codex's double-beat row (10 sessions, 21 months, 95% half-width 0.68%), assuming it shrinks with the square root of
months and grows with the square root of holding time. No guidance outcome was used. Real peer-matched noise may differ.

**Correction.** v1.0 to v1.2 assumed the edge over peers and over SPY were equally large. v1.3 fixed that but misread one of Codex's rows: it already had costs cancelled, and
v1.3 took them off again. With no signal at all, D2 sits below D1 by the trade cost plus however far ordinary event names trail SPY. That lag is the big unknown:

| Ordinary names against SPY, gross, per 10 sessions | Average cost | True edge over peers needed for 80% odds | Odds if the true edge is 2% | Odds if it is 3% |
|---|---:|---:|---:|---:|
| 0.04% ahead (rated stocks, 2017-26) | 0.20% | 1.9% | 87% | 100% |
| 0.04% ahead | 0.47% | 1.9% | 86% | 100% |
| 0.10% behind (in between, for illustration) | 0.20% | 2.1% | 71% | 100% |
| 0.10% behind | 0.47% | 2.3% | 51% | 99% |
| 0.26% behind (all earnings events, 2025-26) | 0.20% | 3.1% | 6% | 76% |
| 0.26% behind | 0.47% | 3.3% | 2% | 54% |

The last two rows come from only 21 months, stretched in a straight line to 62 sessions. They are a bad case, not a forecast. Codex and Claude Code
got the same figures with separate code. **Plain reading: if ordinary stocks trail SPY the way they did in 2025-26, even a real 2% edge over peers would almost never pass.**
The SPY gate stays anyway, because holding SPY is what Ray would otherwise do.

From `power_v14.py`, synthetic noise only, correlation 0.6 between D1 and D2. The D0 conditions and gates 5 to 7 are not simulated, so real odds are lower.
The floor is kept on purpose: a true edge near 1.5% failing half the time or more is the price of not trading something thin. An UNPROVEN result therefore
does not show that no edge exists.

Described, never a gate: CUT (is bad news slower?), HOLD, MIXED; size of raise; dollar-volume thirds; whether the raise exceeded the quarter's own
beat; year by year; IWM; hit rate for +10%; C10; the NONE-inclusive peers; results at raise cut-offs of 0.5% and 2%; EPS_UNKNOWN events alone; every event's reaction-day return. None of these can rescue a failed claim or start a new one on this data.

Known gaps: guidance given only on the call is missed; a between-quarter raise published by wire without an 8-K is missed, so the next release
would wrongly look new (audit A also checks each RAISE for this, by searching the 200 days before it); some companies file the 8-K after the wire release, which makes our entry later, never
earlier; companies that guide are not a random sample.

## 11. Integrity, roles and sign-off

- Order: extraction frozen and hashed; prices up to the close of R joined; Stage 0 report committed; only then prices from the entry open onward,
  and only for the Stage 1 window. An agent that sees a later price early says so.
- Two engines written separately from this text. They must agree on >= 99% of events and within 0.05 points on every mean before anything is posted.
- Proposed: Codex or Queen downloads, extracts and builds the pack (this Claude session cannot reach sec.gov). Claude writes the second engine and
  audits. Neo or another reviewer audits extraction labels and matches blind.
- SEC access: identify the requester in the User-Agent with a contact address that Ray chooses, kept in a local setting and NEVER committed to this
  public repo, stay at or below 5 requests a second (SEC's limit is 10), use the
  nightly bulk submissions file for the filing lists.
- Releases are not republished here: only accession numbers, extracted numbers, short quotes and hashes. Vendor bars stay out of this folder.

| Field | Value |
|---|---|
| Approved by Ray | (pending) |
| Date | |
| Commit and SHA-256 of this file at approval | |
| policy_id | G-v1.5 (claim CNE) |

Ray's decisions: hold of up to 75 sessions, yes; $50 cap, yes (both 2026-12-27). Still open: the SEC contact address, set locally as `SEC_CONTACT`,
and approval of this exact file by its SHA-256.

On approval, register as `R-2026-12-guidance-raise`, gate G0, 1 variant, before any download.

## 12. Changes from G-v1.0 (all before any filing or price was opened)

| # | Problem in v1.0 | Fix | Found by |
|---|---|---|---|
| 1 | Stage 0 banned all returns, yet needed them for peer matching | Prices up to the close of R allowed, nothing after | Claude Code review, relayed by Ray |
| 2 | Odds of passing ignored the minimum-effect floor and so were overstated | Table replaced with simulated odds | Claude Code review, relayed by Ray |
| 3 | Companies that cut guidance could be peers, which would flatter raises | Peers must be HOLD or NONE | Claude |
| 4 | Costs cancel in D1, so the doubled-cost gate tested nothing | Gate moved to D2 | Claude |
| 5 | Stage 1 exits ran into the locked window | Stage 1 stops at R = 2023-08-31 | Claude |
| 6 | Accuracy over all releases would be dominated by easy "no guidance" cases | Separate audits of what is called RAISE and what is missed | Claude |
| 7 | A raise announced between quarters would be counted as new at the next release | Item 7.01 and 8.01 releases update the previous guidance | Claude |

## 13. Changes from G-v1.1

| # | Problem | Fix | Found by |
|---|---|---|---|
| 8 | A between-quarter update without a number still hid old news | Next event is class NONE; wire-only cases checked in audit A | Claude Code review, point 3 |
| 9 | No spending cap, no named model, no pilot | Named model, 2016-only pilot, $50 cap | Claude Code review, point 4 |
| 10 | SEC contact address not raised as a decision | Listed for Ray; never committed | Claude Code review |
| 11 | Holding period may not fit how Ray trades | Listed for Ray | Claude Code review |

## 14. Changes from G-v1.2

Codex reviewed v1.1 (`../../codex/guidance-revisions-transcripts-20261227/GUIDANCE_REVIEW.md`). Its six points, and one error found while checking it:

| # | Codex point | Answer |
|---|---|---|
| 12 | 1. Fix the denominator and historical identity first | Done, section 3 |
| 13 | 2. Acceptance is not publication; "full session" was wrong | Done, section 5. SEC rule for filings after 17:30 checked on sec.gov |
| 14 | 3. Fiscal year, consensus vs guidance, evidence quotes, missing EPS, a recall audit with enough true raises | Done, sections 4 and 7 |
| 15 | 4. The last trade is not an exit you could have had | Done, table in section 5 |
| 16 | 5. Freeze peers and cut points; call Stage 2 replication | Done, sections 6 and 9 |
| 17 | 6. A portfolio test only after success | Done, section 9 |
| 18 | C10 as the main claim | NOT followed. Reason in section 1, odds in section 10. Ray may overrule |
| 19 | (Claude) The odds ignored that costs count against SPY but not against peers | Corrected, section 10 |


## 15. Changes from G-v1.3

Reviews: Codex on v1.2 and v1.3, Claude Code on v1.3, Neo on v1.2, all in `../../reviews/`.

| # | Point | Raised by | Answer |
|---|---|---|---|
| 20 | One input to the odds had costs taken off twice | Codex; confirmed by Claude Code | Corrected, section 10 |
| 21 | A losing trade could pass if peers and SPY lost more | Codex, Claude Code | D0 added to gates 4 and 6, and to Stage 2 |
| 22 | NONE is not "unchanged"; earlier reporters have a head start | Codex, Claude Code, Neo | HOLD only, same day first, fallback fixed, gate 7 |
| 23 | Settling a halt or deal could open 2024 prices | Codex, Claude Code | Hard cutoff 2023-12-29 |
| 24 | Dissemination time and SEC holidays | Codex | Section 5 |
| 25 | Model thinks by default, rejects a temperature setting; the cap could be overshot | Claude Code, Codex | Low effort, 1,200-token ceiling, worst case reserved before sending, repeat test |
| 26 | Organic and constant currency mixed; exact threshold; denominator; pass mark for identity checks; prompt repair | Codex | Sections 3, 4 and 7 |
| 27 | 1% threshold: show sensitivity and audit near the line | Neo, Codex | Audit D; 0.5% and 2% described only |
| 28 | Small-stock costs are guesses | Neo | Still guesses. Measured on 2016 if quotes are available; can only go up |
| 29 | Dividends | Codex | Reported beside the price-only result |

Not adopted: matching on industry (Neo). There is no dated industry source in MAS, and using today's labels would look ahead.
Also not adopted: requiring the D0 interval above zero for a PASS. Codex asked for it only for a claim of profitability, and that is how it is used.

## 16. Changes from G-v1.4: wording only

From Claude Code's error check of v1.4, agreed by Codex. No threshold, window, claim, peer design or budget changed.

| # | Fix | Section |
|---|---|---|
| 30 | A company that cut or raised its EPS guidance is not an "unchanged" peer | 6 |
| 31 | A numberless update in an earnings release also makes the next event NONE | 4 |
| 32 | Reaction return starts at the last close before the release | 6 |
| 33 | The exit waits for the next fiscal quarter's release, not an amendment | 5 |
| 34 | Reaching the cap stops the run; no partial sample | 4 |
| 35 | Treatment of a few unresolved prices | 5 |
| 36 | Stage 2 pooled intervals are those of D1 and D2 | 9 |
| 37 | Policy file brought into line; the text governs | top |
| 38 | Peers can be removed after the freeze, never replaced (Codex) | 6 |
