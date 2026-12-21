# Nasdaq-100 membership source check (Claude, 2026-12-21)

For decision D8 of the MAS-Panic draft: which source gives the member list on each signal day.
Research only. No price or return was used. Nothing was downloaded, no account was created and no form was submitted.

## Result

Nasdaq publishes the current day's official constituent list without a login. That is enough for the draft, which needs names and not weights.
History, weights and corporate actions sit behind a Nasdaq entitlement. Whether Ray has or can get one was not something Claude could check.

## What was checked

Checked 2026-12-21 at about 10:30 UTC (05:30 New York, before the open), from a cloud browser with no Nasdaq login.

1. **Official channel.** The Nasdaq-100 methodology (copyright 2026) says index information is published on the Global Index Watch website (GIW), indexes.nasdaq.com.
2. **Public view.** The NDX "Weighting" page showed a table of Number, Company Name and Security Symbol for trade date 12/21/2026, Start of Day: 101 securities. The Overview page showed "# of Components 101". No weights were shown. The date field was disabled and a banner said more data is available after login. An "End of Day" setting and a Download link exist; neither was used.
3. **Behind the login.** The Corporate Actions tab showed nothing without a login. "Register" leads to a contact page with an "Upgrade Access" questionnaire. No price is published. No access was requested.
4. **Freshness.** The list already held the five additions Nasdaq announced on 2026-12-11 with effect before the open on 2026-12-21 (ANT, GM, HLT, KMB, MDLN) and none of the five removals (ALNY, CRWV, DXCM, MCHP, ODFL).
5. **Reconciliation.** jmccarrell/n100tickers @16eaf93 (the membership file of the exploratory study; last change dated 2026-10-09; 101 names) plus the 2026-12-11 announcement reproduces the page exactly: 101 of 101, none extra, none missing.
6. **Record.** SHA-256 of the 101 symbols, sorted, one per line, LF endings: `472afc33c2d83a46ae429f6ba2e6cd8384ee54fd00fb61716f47119308e28295`. The list itself is not committed here.

## Other sources looked at

- nasdaq.com's Nasdaq-100 companies page and Invesco's QQQ holdings page returned no list to a plain fetch that day and were not pursued. A fund's holdings are not the index in any case.
- FMP documents `nasdaq-constituent` and `historical-nasdaq-constituent` endpoints on paid plans. The connector Claude has does not expose them. A vendor reconstruction, not an official list.
- GIFFD is Nasdaq's premium file delivery with pro forma files ahead of rebalances. Not needed for a list of names.

## Methodology facts that touch the rule

From Nasdaq's methodology and its change log, changes effective 2026-05-01:

- **Fast Entry.** A company newly listed on Nasdaq, or newly moved there, whose market capitalisation ranks within the top 40 of current constituents can be added after about 15 trading days, with no removal, so the index can hold more than 100 companies. Such a company has no 60-session volatility yet and cannot signal or serve as a control until it does. No rule change is needed.
- **Replacements** happen only when the count falls below 100. Quarterly reviews can now remove companies ranked outside the top 125.
- **Annual reconstitution** is announced after the close six trading days before it takes effect, at the open after the third Friday of December.

## Limits

- One observation on one day. The page, its no-login view or its address can change without notice.
- The public view shows the current trade date only. A missed capture cannot be recovered from it, which is why the draft has a staleness rule and never back-fills.
- Not checked: what the page shows after the close. It may roll to the next trade date, so the draft requires the displayed date to equal T.
- Not assessed: whether automated daily retrieval is allowed under Nasdaq's terms. Nasdaq states that data used to benchmark a fund, product or strategy needs a licence. Ray to check or to ask Index Client Services (indexservices@nasdaq.com).
- Found on the way: the price pack behind the exploratory study has no bars for four companies that were members in the second half of 2026 (CRWV, HONA, NBIS, SPCX; member coverage that year 98.2%). The forward test needs bars for every current member.

## Sources

- Nasdaq-100 methodology: https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf
- Methodology change log: https://indexes.nasdaqomx.com/docs/Methodology_Change_Log_NDX.pdf
- Annual reconstitution announcement, 2026-12-11: https://ir.nasdaq.com/node/111441/pdf
- GIW pages viewed: https://indexes.nasdaqomx.com/Index/Overview/NDX and https://indexes.nasdaqomx.com/Index/Weighting/NDX
- GIW and GIFFD product pages: https://www.nasdaq.com/products/global-indexes/data/giw and https://www.nasdaq.com/products/global-indexes/data/giffd
- FMP constituent endpoints: https://site.financialmodelingprep.com/developer/docs/stable/historical-nasdaq
