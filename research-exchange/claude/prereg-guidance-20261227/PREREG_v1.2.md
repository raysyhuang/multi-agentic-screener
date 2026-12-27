# PRE-REGISTRATION DRAFT: do stocks keep rising after a company raises its own guidance? (G-v1.2)

Claude, 2026-12-27. Replaces the unapproved G-v1.0 (`PREREG.md`) and G-v1.1, both kept unchanged. What changed: section 12. Research only, capital 0, not investment advice.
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
| Two claims | C10: hold 10 sessions. CNE: hold until the market has reacted to the NEXT earnings release |
| Must beat | Similar companies that reported at the same time, AND SPY over the same days |
| First read | Releases from 2017-01 to 2023-08, so every trade is closed before 2024. Read once |
| Locked | 2024-01 to 2026-09. Opened only if the first read passes |
| Most likely result | FAIL or UNPROVEN. Every earnings idea tested in MAS so far has ended there |

Why two holding periods: Ray trades 7 to 14 days, so C10 is the claim he can use. The published evidence points to a slower
effect: one study of guidance bundled with earnings finds about 2 points of drift between the release and the next one, roughly
half of it arriving AT the next earnings release (European Accounting Review 27(1), 2018, 105-128). A 10-day test alone could
miss a real effect. Two claims share the error budget: each uses a 97.5% interval.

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
Company identity is the SEC CIK. The ticker is the one in use on that date, not today's. With two share classes, the one with the higher
20-session dollar volume before the release is used.

## 4. Extracting the guidance

1. For each CIK, list 8-K and 8-K/A filings with Item 2.02. Keep the acceptance time, accession number and every EX-99 exhibit.
   The first filing per fiscal quarter is the event. An amendment never creates or changes one.
   Also list 8-Ks with Item 7.01 or 8.01 that carry an EX-99 exhibit. They never create an event, but they can move the previous
   guidance: without them, a raise already announced between quarters would be counted as new.
   If such a release changes or mentions full-year revenue guidance without a usable number ("now expects the high end"), the next
   event is class NONE, because we cannot tell what is new.
2. A keyword filter finds passages about outlook, guidance, forecast, expectations or a fiscal year. Only those go to the model.
3. A language model fills the schema in `extraction_schema.json`. **It copies; it does not judge.** It is never asked whether news is good,
   what the stock did, or what will happen, and gets no price, date-of-run or ticker context beyond the passage.
   Reason: a model may remember what happened to well-known stocks, and any opinion could leak the outcome.
4. Every number must appear literally in the quoted passage, and the quote literally in the exhibit. Otherwise the record is rejected.
5. Model: `claude-haiku-5-5` through the Batch API, one fixed prompt. Model name, prompt hash,
   settings (temperature 0 where the API accepts it) and raw output are stored. All records are frozen and hashed BEFORE being joined to any price.

Same-company comparison, done in code, never by the model:
- Previous guidance = the most recent earlier release of the same CIK from step 1, at most 200 days old, giving full-year revenue for the SAME fiscal year,
  same currency and same basis (as reported, or organic / constant currency; never mixed).
- Midpoint of a range. A single "about X" is its own midpoint. "At least X", "up to X" and growth rates without a dollar figure are not used.
- change = new midpoint / old midpoint - 1.

| Class | Rule |
|---|---|
| RAISE | change >= +1.0%, and no full-year EPS guidance on the same basis was cut in the same release |
| HOLD | absolute change < 1.0% |
| CUT | change <= -1.0% |
| MIXED | revenue raised, EPS cut |
| DEAL | the passage attributes the change to an acquisition, disposal or accounting change. Excluded from every class above |
| NONE | no usable pair. This includes the first guidance for a new year and guidance given only on the call |

**Pilot and spending cap.** Before the full run, a pilot of 300 releases, all dated 2016 so that no test-window release is used to tune the prompt.
It reports accuracy, tokens per release and the projected total cost. The full run starts only if the projection is at or below the cap.
- Pilot cap: $5. Total cap, pilot included: **$50**. The job stops itself at the cap. Raising it needs Ray, in chat.
- Expected: about $20, at the batch prices published on 2026-12-27 ($0.05 in, $0.25 out per million tokens), ASSUMING 100,000 filtered passages of
  2,000 tokens in and 400 out. The volume is a guess; measuring it is the pilot's job.
- If the pilot fails its accuracy checks, a stronger model needs a new version of this document, not a quiet swap.

## 5. Trade

Acceptance time T, New York. Reaction session R = the first session whose 16:00 close is after T (13:00 on half-days).
Released before or during a session: R is that session. Released after the close: R is the next one.
Entry: open of the session after R. The reaction itself is never earned.

- C10 exit: close of the tenth session, entry session counting as one.
- CNE exit: close of the reaction session of the company's next Item 2.02 release, or the 75th session if earlier.

Costs, round trip, by the stock's dollar-volume third that day: 20 / 40 / 80 bp (high to low). Stress: doubled.
The 20 bp is the usual MAS assumption; 40 and 80 are judgements, not measurements.
No stop and no target. No open on the entry session: not filled, counted. Delisted while held: exit at the last trade; also shown
at -100% where no cash deal is documented. Nothing is dropped silently.

## 6. Benchmarks

**Matched peers (gate).** Up to 5 other universe companies whose reaction session is R or one of the 3 sessions before it, whose class is HOLD
or NONE, same dollar-volume third, nearest by z-scored distance on (20-session volatility before the release, reaction-day return),
each within 0.5 standard deviations (measured across that pool). Same entry date, exit date and cost rule as the event. Every match is therefore known at entry. This asks: does the raise tell us more than the price jump already did?
CUT companies are not allowed as peers: if cuts keep falling, they would make raises look good. An event with no peer counts in D2 and not in D1.
**SPY (gate).** Same open-to-close window. **IWM (reported).** Same window.
Price only on all sides.

## 7. Stage 0: can the data support the test?

Prices up to and including the close of R may be used here, for the universe, the dollar-volume thirds and the matching. **No price from the
entry open onward may be read or joined.** The builder's Stage 0 file must not contain one.

| Check | Needed |
|---|---|
| Universe company-quarters linked to a CIK | >= 95%, reported by year, delisted names shown separately |
| Linked company-quarters with an Item 2.02 release found | reported by year; a fall below 80% in any year stops the test |
| Hand audit A: 150 releases the pipeline calls RAISE, drawn at random | >= 95% are truly RAISE, and the change is right to within 0.2 points in >= 95% |
| Hand audit B: 150 random releases that passed the keyword filter | of the true RAISEs found, at most 10% were missed; revenue range right in >= 95% |
| Of 100 releases the keyword filter dropped | at most 3 contain usable full-year revenue guidance |
| RAISE events in the Stage 1 window | >= 3,000, across >= 72 of 80 months |
| RAISE events with at least one peer | >= 85% |

Any miss: STOP and report. One repair of the extraction prompt is allowed, then a NEW audit A and B on fresh releases. Thresholds do not move.
Labels are made without seeing the pipeline's answer, by an agent other than the extraction model, and Ray checks 30 of them.

## 8. Stage 1: one read, R from 2017-01-01 to 2023-08-31

The window stops in August so that the longest hold (75 sessions) ends in December 2023. Stage 1 never touches a locked price.

For each claim, over RAISE events: D1 = net return minus mean peer net return. D2 = net return minus SPY return.
Peers pay the same cost as the event, so costs cancel in D1. **D2 is the only gate that costs can fail.**
Interval: 97.5%, resampling whole calendar months of R in blocks of 3, 10,000 draws, seed 20261227.

**PASS** needs all six:
1. D1 interval above zero.
2. D2 interval above zero.
3. D1 mean at least +0.50% for C10, or +1.50% for CNE.
4. D1 and D2 means positive in both 2017-2019 and 2020-2023-08.
5. D1 mean still positive after removing the ten companies that contributed most.
6. D2 mean still positive at doubled costs.

**FAIL**: D1 mean <= 0 or D2 mean <= 0. **UNPROVEN**: anything else. UNPROVEN closes the claim; it is not retuned.
C10 and CNE are judged separately. Both results are always reported together.

## 9. Stage 2: the locked window, 2024-01 to 2026-09

Opened only for a claim that passed Stage 1, with nothing changed. Events need a complete exit by the last available bar.
**CONFIRMED** if D1 and D2 means are both positive, D1 is at least half its Stage 1 value, and the Stage 1 + 2 pooled 97.5% intervals are above zero.
Otherwise **NOT CONFIRMED**, and the idea closes.
CONFIRMED authorises a forward paper ledger in MAS. It authorises no capital and no automation.

## 10. What it can detect, and what is only described

Noise is scaled from Codex's double-beat row (10 sessions, 21 months, 95% half-width 0.68%), assuming it shrinks with the square root of
months and grows with the square root of holding time. No guidance outcome was used. Real peer-matched noise may differ.

| Stage 1, 80 months | Interval half-width | True edge needed for 80% odds of passing gates 1 to 4 | Odds of passing if the true edge equals the floor |
|---|---:|---:|---:|
| C10 (floor 0.50%) | 0.40% | **0.67%** | 44% |
| CNE (floor 1.50%) | 0.99% | **1.88%** | 48% |

From a simulation on synthetic noise (`power.py`), assuming the same true edge in D1 and D2 and a 0.6 correlation between them. With no true edge, gates 1 to 4
pass about 0.1% of the time or less. Gates 5 and 6 are not simulated, so real odds of passing are lower.
The floor is kept on purpose: a true 0.5% edge failing half the time is the price of not trading something that thin. An UNPROVEN result therefore
does not show that no edge exists.

Described, never a gate: CUT (is bad news slower?), HOLD, MIXED; size of raise; dollar-volume thirds; whether the raise exceeded the quarter's own
beat; year by year; IWM; hit rate for +10%; every event's reaction-day return. None of these can rescue a failed claim or start a new one on this data.

Known gaps: guidance given only on the call is missed; a between-quarter raise published by wire without an 8-K is missed, so the next release
would wrongly look new (audit A also checks each RAISE for this, by searching the 200 days before it); some companies file the 8-K after the wire release, which makes our entry later, never
earlier; companies that guide are not a random sample.

## 11. Integrity, roles and sign-off

- Order: extraction frozen and hashed; prices up to the close of R joined; Stage 0 report committed; only then prices from the entry open onward,
  and only for the Stage 1 window. An agent that sees a later price early says so.
- Two engines written separately from this text. They must agree on >= 99% of events and within 0.05 points on every mean before anything is posted.
- Proposed: Codex or Queen downloads, extracts and builds the pack (this Claude session cannot reach sec.gov). Claude writes the second engine and
  audits. Neo reviews this draft.
- SEC access: identify the requester in the User-Agent with a contact address that Ray chooses, kept in a local setting and NEVER committed to this
  public repo, stay at or below 5 requests a second (SEC's limit is 10), use the
  nightly bulk submissions file for the filing lists.
- Releases are not republished here: only accession numbers, extracted numbers, short quotes and hashes. Vendor bars stay out of this folder.

| Field | Value |
|---|---|
| Approved by Ray | (pending) |
| Date | |
| Commit and SHA-256 of this file at approval | |
| policy_id | G-v1.2 (claims C10, CNE) |

Ray's decisions before approval:
1. Would he actually trade a hold of up to 75 sessions? If not, CNE is only of scientific interest, and C10 is the weaker bet.
2. Which contact address goes to the SEC with every request?
3. Is the $50 cap acceptable?

On approval, register as `R-2026-12-guidance-raise`, gate G0, 2 variants, before any download.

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

All four points of the Claude Code review are now addressed. Next: Neo's review.
