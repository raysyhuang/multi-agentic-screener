# Nasdaq-100 membership source check (Claude, 2026-12-21; revised the same day after the round-3 review)

For the membership rule of the MAS-Panic draft: which source gives the member list on each signal day.
Research only. No price or return was used. Nothing was downloaded, no account was created and no form was submitted.
This note reports what Nasdaq's pages and terms say. It does not judge what is lawful.

## Result

1. Nasdaq shows the current day's official constituent list on a public page. That part of the first version of this note stands.
2. Nasdaq's published terms do not allow recording it. The first version left the terms "not assessed" and still recommended the page. The round-3 reviewer checked them; Claude has now read them and agrees. The recommendation is withdrawn.
3. The final draft (v1.3) therefore names no channel. It requires one that Ray is permitted to use, settled before launch.

## What the terms say

Read on 2026-12-21 at nasdaq.com/legal, the page the Global Index Watch site's own footer links to as "Legal":

- Section 2 bars using any process, automated or manual, to capture data or content from the service.
- Section 7 bars scraping, data mining and automated or manual capture for data analysis without express written permission, and bars copying, publishing or building derivative works from the content without prior written approval.
- Section 11 bars storing content for later use.
- Section 6 grants a personal, limited, revocable licence for personal, non-commercial use.
- The terms cover any Nasdaq page or service. They do not name indexes.nasdaq.com, and the Global Index Watch site's own disclaimer page says nothing on these points.
- No licensing contact is given there. The Global Index Watch contact page lists Index Client Services, indexservices@nasdaq.com.

A daily record of the list, kept for ten years and used in a research ledger, is the kind of capture and storage those sections describe.

## Channels that could satisfy the draft

| Channel | What is needed | Known so far |
|---|---|---|
| (a) Nasdaq entitlement to Global Index Watch or GIFFD | An application through Index Client Services | Gives weights, history and corporate actions as well. No price is published |
| (b) The public page, with Nasdaq's written confirmation | An email to Index Client Services describing the use, and a written yes | Cheapest if granted. Unknown whether Nasdaq grants it |
| (c) A licensed vendor with point-in-time membership for each session | A subscription whose terms cover this use | Norgate Data lists Nasdaq-100 constituent history from 1990 for US subscribers at its top levels; it would also serve the historical replication in `trackb/`. FMP documents constituent endpoints on paid plans. Timeliness and terms of either are unconfirmed |

A list rebuilt from Nasdaq's press releases and a community file is what the exploratory study used. It reconciled exactly on the one day checked, but it is nobody's official record and is not offered as a channel.

## What was observed on 2026-12-21

Checked at about 10:30 UTC (05:30 New York, before the open), from a cloud browser with no Nasdaq login.

1. **Official channel.** The Nasdaq-100 methodology (copyright 2026) says index information is published on the Global Index Watch website, indexes.nasdaq.com.
2. **Public view.** The NDX "Weighting" page showed a table of Number, Company Name and Security Symbol for trade date 12/21/2026, Start of Day: 101 securities. The Overview page showed "# of Components 101". No weights were shown. The date field was disabled and a banner said more data is available after login. An "End of Day" setting and a Download link exist; neither was used.
3. **Behind the login.** The Corporate Actions tab showed nothing without a login. "Register" leads to a contact page with an "Upgrade Access" questionnaire. No price is published. No access was requested.
4. **Freshness.** The list already held the five additions Nasdaq announced on 2026-12-11 with effect before the open on 2026-12-21 (ANT, GM, HLT, KMB, MDLN) and none of the five removals (ALNY, CRWV, DXCM, MCHP, ODFL).
5. **Reconciliation.** jmccarrell/n100tickers @16eaf93 (the membership file of the exploratory study; last change dated 2026-10-09; 101 names) plus the 2026-12-11 announcement reproduced the page exactly: 101 of 101, none extra, none missing.

## What Claude did with the page, for the record

- One viewing, on one day, to learn whether the page exists and what it shows.
- The symbols were compared once with the membership file. Claude's working copy of them has been deleted. The list was never committed.
- This note keeps the count and a SHA-256 of the sorted symbols (`472afc33c2d83a46ae429f6ba2e6cd8384ee54fd00fb61716f47119308e28295`), which went into the branch history with the first version.
- No further viewing or capture will be made for this project without permission from Nasdaq.

## Methodology facts that touch the rule

From Nasdaq's methodology and its change log, changes effective 2026-05-01:

- **Fast Entry.** A company newly listed on Nasdaq, or newly moved there, whose market capitalisation ranks within the top 40 of current constituents can be added after about 15 trading days, with no removal, so the index can hold more than 100 companies. Such a company has no 60-session volatility yet and cannot signal or serve as a control until it does. No rule change is needed.
- **Replacements** happen only when the count falls below 100. Quarterly reviews can now remove companies ranked outside the top 125.
- **Annual reconstitution** is announced after the close six trading days before it takes effect, at the open after the third Friday of December.

## Limits

- One observation on one day. The page, its no-login view or its address can change without notice.
- The terms were read in a stored copy of the page dated 2026-12-19. Nasdaq may have separate terms for index data that were not found.
- Whether Nasdaq would grant written permission, and what an entitlement costs, is unknown.
- Found on the way: the price pack behind the exploratory study has no bars for four companies that were members in the second half of 2026 (CRWV, HONA, NBIS, SPCX; member coverage that year 98.2%). The forward test needs bars for every current member.

## Sources

- Nasdaq terms of use: https://www.nasdaq.com/legal
- Nasdaq-100 methodology: https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf
- Methodology change log: https://indexes.nasdaqomx.com/docs/Methodology_Change_Log_NDX.pdf
- Annual reconstitution announcement, 2026-12-11: https://ir.nasdaq.com/node/111441/pdf
- Global Index Watch pages viewed: https://indexes.nasdaqomx.com/Index/Overview/NDX and https://indexes.nasdaqomx.com/Index/Weighting/NDX
- Global Index Watch disclaimer: https://indexes.nasdaqomx.com/Home/Disclaimer
- Global Index Watch and GIFFD product pages: https://www.nasdaq.com/products/global-indexes/data/giw and https://www.nasdaq.com/products/global-indexes/data/giffd
- Norgate data content: https://norgatedata.com/data-content-tables.php
- FMP constituent endpoints: https://site.financialmodelingprep.com/developer/docs/stable/historical-nasdaq
