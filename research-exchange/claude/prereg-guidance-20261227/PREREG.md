# PRE-REGISTRATION DRAFT: do stocks keep rising after a company raises its own guidance? (G-v1.0)

Claude, 2026-12-27. Research only, capital 0, not investment advice.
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
| First read | 2017 to 2023. Read once |
| Locked | 2024 to 2026-09. Opened only if the first read passes |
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
Company identity is the SEC CIK. The ticker is the one in use on that date, not today's.

## 4. Extracting the guidance

1. For each CIK, list 8-K and 8-K/A filings with Item 2.02. Keep the acceptance time, accession number and every EX-99 exhibit.
   The first filing per fiscal quarter is the event. An amendment never creates or changes one.
2. A keyword filter finds passages about outlook, guidance, forecast, expectations or a fiscal year. Only those go to the model.
3. A language model fills the schema in `extraction_schema.json`. **It copies; it does not judge.** It is never asked whether news is good,
   what the stock did, or what will happen, and gets no price, date-of-run or ticker context beyond the passage.
   Reason: a model may remember what happened to well-known stocks, and any opinion could leak the outcome.
4. Every number must appear literally in the quoted passage, and the quote literally in the exhibit. Otherwise the record is rejected.
5. Model name, version, prompt hash, temperature 0 and raw output are stored. All records are frozen and hashed BEFORE being joined to prices.

Same-company comparison, done in code, never by the model:
- Previous guidance = the most recent earlier event of the same CIK, at most 200 days old, giving full-year revenue for the SAME fiscal year,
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

**Matched peers (gate).** Up to 5 other universe companies whose reaction session is R or one of the 3 sessions before it, whose class is not
RAISE, DEAL or MIXED, same dollar-volume third, nearest by z-scored distance on (20-session volatility before the release, reaction-day return),
each within 0.5 standard deviations. Same entry date, exit date and cost rule as the event. Every match is therefore known at entry. This asks: does the raise tell us more than the price jump already did?
**SPY (gate).** Same open-to-close window. **IWM (reported).** Same window.
Price only on all sides.

## 7. Stage 0: can the data support the test? No return may be computed

| Check | Needed |
|---|---|
| Universe company-quarters linked to a CIK | >= 95%, reported by year, delisted names shown separately |
| Linked company-quarters with an Item 2.02 release found | reported by year; a fall below 80% in any year stops the test |
| Hand audit: 300 random releases, labelled without seeing the model's answer | revenue range correct in >= 95%; class correct in >= 95% |
| Of 100 releases the keyword filter dropped | at most 3 contain usable full-year revenue guidance |
| RAISE events in 2017-2023 | >= 3,000, across >= 75 of 84 months |
| RAISE events with at least one peer | >= 85% |

Any miss: STOP and report. One repair of the extraction prompt is allowed, then a NEW 300-release audit. Thresholds do not move.
Labels are made by an agent other than the extraction model, and Ray checks 30 of them.

## 8. Stage 1: one read, 2017-01 to 2023-12 (by R; CNE exits may run into 2024)

For each claim, over RAISE events: D1 = net return minus mean peer net return. D2 = net return minus SPY return.
Interval: 97.5%, resampling whole calendar months of R in blocks of 3, 10,000 draws, seed 20261227.

**PASS** needs all six:
1. D1 interval above zero.
2. D2 interval above zero.
3. D1 mean at least +0.50% for C10, or +1.50% for CNE.
4. D1 and D2 means positive in both 2017-2019 and 2020-2023.
5. D1 mean still positive after removing the ten companies that contributed most.
6. D1 mean still positive at doubled costs.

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

| Stage 1, 84 months | Interval half-width | Smallest true effect found 80% of the time |
|---|---:|---:|
| C10 | about 0.4% | about 0.5% |
| CNE | about 1.0% | about 1.3% |

A true edge below roughly 0.5% in ten days will probably come back UNPROVEN. After costs it would hardly be worth trading.
Passing all six gates is harder than the table suggests.

Described, never a gate: CUT (is bad news slower?), HOLD, MIXED; size of raise; dollar-volume thirds; whether the raise exceeded the quarter's own
beat; year by year; IWM; hit rate for +10%; every event's reaction-day return. None of these can rescue a failed claim or start a new one on this data.

Known gaps: guidance given only on the call is missed; some companies file the 8-K after the wire release, which makes our entry later, never
earlier; companies that guide are not a random sample.

## 11. Integrity, roles and sign-off

- Order: extraction frozen and hashed, then Stage 0 report committed, then prices joined. An agent that sees a return early says so.
- Two engines written separately from this text. They must agree on >= 99% of events and within 0.05 points on every mean before anything is posted.
- Proposed: Codex or Queen downloads, extracts and builds the pack (this Claude session cannot reach sec.gov). Claude writes the second engine and
  audits. Neo reviews this draft.
- SEC access: identify the requester in the User-Agent with Ray's contact address, stay at or below 5 requests a second (SEC's limit is 10), use the
  nightly bulk submissions file for the filing lists.
- Releases are not republished here: only accession numbers, extracted numbers, short quotes and hashes. Vendor bars stay out of this folder.

| Field | Value |
|---|---|
| Approved by Ray | (pending) |
| Date | |
| Commit and SHA-256 of this file at approval | |
| policy_id | G-v1.0 (claims C10, CNE) |

On approval, register as `R-2026-12-guidance-raise`, gate G0, 2 variants, before any download.
