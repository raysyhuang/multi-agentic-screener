# Track B: independent historical replication of the panic-washout rule. Feasibility (Claude, 2026-12-21)

Assessment only. Research only. Capital 0. Not investment advice.
No stock price from any candidate window was loaded. No signal, return or outcome was computed on any of them.
The one computation here is a count of stress episodes from Cboe VIX closes (`vol_episodes.py`).

Asked for in the round-3 review of MAS-Panic v1.2 (ChatGPT, relayed by Ray on 2026-12-21): assess independent historical replication on untouched data, without inspecting outcomes.

## Why look backward at all

The forward test in MAS-Panic v1.3 reads once after about ten stress episodes, which took 3.3 to 9.2 years historically. On synthetic outcomes it confirms a true edge of +1% per trade in 21 to 30% of cohorts. History that nobody here has opened could supply further episodes now.

## What counts as independent

The unit of evidence is the stress episode, not the trade.

- More names inside the same episodes add little. In the precision study, going from 300 to 1,000 entries at ten episodes raised the chance of PASS at +1% from 27% to 39%. Thirty episodes with the same 1,000 entries gave 67%.
- So the ranking is: new time periods first, new markets in already-used periods second, more names in the same market and periods last.
- Used already, and therefore not available: Nasdaq-100, 2007-01-03 to 2026-11-12.

## Short answer

| Candidate | New episodes | Data in hand | Main obstacle | Rank |
|---|---|---|---|---|
| 1. US Nasdaq-100, 1990 to 2006 | 18, all in new time | None | A licence for pre-2003 US data with delisted names and index membership; overlap with prereg-20261205's unseen window | First |
| 2. Japan large caps, 2008 to 2026 | Unknown until counted; most will coincide with the used US window | None | New data pipeline; stress threshold must be fixed before any stock data is opened | Second |
| 3. Europe large caps, 1999 to 2026 | Unknown until counted; 1999 to 2006 is new time | None | No price source with delisted names identified | Third |

No candidate can be run today. Candidate 1 is the only one that needs no new design choice.
One leg alone will not settle an edge of +1% either. A pooled design across legs is what could.

## Candidate 1: US Nasdaq-100, 1990 to 2006

Same index, same VIX threshold, same rule, same code, earlier years. Nothing to choose.

Stress structure from VIX closes alone:

| Window | Sessions | VIX >= 25 | Episodes | Of 3 stressed sessions or fewer | Three longest hold |
|---|---|---|---|---|---|
| 1990 to 2006 | 4,284 | 718 (16.8%) | 18 | 4 | 60% of stressed sessions |
| 1997 to 2006 | 2,514 | 627 (24.9%) | 15 | 4 | 67% |
| 1990 to 1996 | 1,770 | 91 (5.1%) | 3 | 0 | 100% |
| Used window, 2007 to 2026-11-12 | 4,998 | 884 (17.7%) | 35 | 14 | 50% |

Episodes, 1990 to 2006 (first to last stressed session, stressed sessions):
1990-01-15 to 01-31 (8); 1990-08-03 to 11-12 (68); 1990-12-28 to 1991-01-18 (15); 1997-09-04 to 09-15 (4); 1997-10-27 to 1998-01-13 (43); 1998-04-27 (1); 1998-06-15 (1); 1998-07-28 to 1999-06-15 (165); 1999-08-02 to 08-12 (9); 1999-09-16 to 10-19 (14); 2000-01-04 to 02-25 (7); 2000-03-30 to 05-23 (31); 2000-10-11 to 2001-01-16 (49); 2001-02-21 to 05-03 (44); 2001-07-24 (1); 2001-08-30 to 12-13 (57); 2002-02-05 to 02-07 (3); 2002-06-13 to 2003-04-10 (198).
No session from 2003-04-11 to the end of 2006 closed at or above 25.

Size, by extrapolation only: the used window produced 1.47 matched entries per stressed session, which would give about 1,050 entries here. No signal was counted.

What the precision tables say about a cohort of this size (synthetic; base and harsher scenario):

| Episodes, entries | +1.0% | +1.5% | +2.0% |
|---|---|---|---|
| 15, 650 | 44.5% / 28.6% | 74.7% / 54.8% | 92.5% / 76.6% |
| 20, 900 | 54.8% / 37.3% | 85.6% / 66.8% | 97.0% / 86.5% |

Two long episodes hold half of the stressed sessions, which would pull these down.

Data needed: daily open, high, low, close with delisted names from late 1989 to 2006, and point-in-time membership for 1990 to 2006.

What exists:
- The branch holds no bar before 2006. The membership file used so far starts in 2007.
- Massive's history starts on 2003-09-10. The last stressed session of this window is 2003-04-10. Massive therefore contains no stressed session before 2007 and cannot supply this leg.

Sources found (terms and depth to be confirmed with each vendor before buying):
- Norgate Data lists historical index constituents for the Nasdaq-100 from January 1990 and for the S&P 500 from March 1957, and US delisted securities from 1950, at its Platinum or Diamond level. One licence would cover both needs. It does not sell constituent lists as files; membership is read through its database.
- Sharadar and AlgoSeek list US daily prices with delisted names from 1998. Neither lists Nasdaq-100 membership.
- Siblis Research sells index constituent change histories. LSEG Datastream has leavers and joiners from 1994 for institutions.

Three things to settle first:
1. **Overlap with prereg-20261205.** Its unseen windows are the S&P 500 in 1997 to 2004 (A-hist) and the Nasdaq-100 in 1997 to 2006 (B-hist-3), with a hard rule that no rule return is computed there. A washout study is a different rule, and A-v1.0 and B-v1.0 are frozen by hash, so it cannot tune them. It would still open daily outcomes in years that test calls unseen. Ray's choice: run the momentum historical tests first, or record that a separately pre-registered daily study may open those years.
2. **Shared need.** B-hist-3 is optional and waits on "a verifiable point-in-time Nasdaq-100 membership source before 2007". The same source serves both studies.
3. **The era.** Fractional prices and wide spreads before 2001 make 20 bp a round trip too low; a higher cost row is needed. Members that went bankrupt make the delisting rule matter. The index had no annual reconstitution before October 1993.

Prior literature: Nagel (2012, "Evaporating Liquidity") reports that returns to short-term reversal strategies rise with the VIX, on US data that include the 1998 and 2000 to 2002 episodes. A pass here would be less of a surprise than in a market nobody has studied, and a null would be the more informative result.

## Candidate 2: Japan large caps, 2008 to 2026

- Volatility index: the Nikkei Stock Average Volatility Index, published since 2010-11-19 with history back to 1989-06-12.
- Membership: Nikkei publishes the Nikkei 225's history of component changes, so a point-in-time list can be rebuilt.
- Prices: J-Quants, the Japan Exchange Group's API for individuals, serves daily open, high, low, close including delisted issues over their listed life. Its longest plan starts on 2008-05-07. It adjusts for splits and reverse splits only.
- Window, after the 60-session lookback: about 2008-08 to 2026.

Evidence value: new stocks and a new market, but most stress periods will coincide with the used US window (2008, 2011, 2015-16, 2018, 2020, 2022). Local episodes add something.

Choices that must be fixed before any Japanese stock price is opened:
- The stress threshold. Proposed: the level the local index exceeds on the same share of sessions as VIX >= 25 did in the used window, 17.69%. It needs index levels only. A flat 25 as a sensitivity row.
- The universe (Nikkei 225 or TOPIX 100), the treatment of daily price limits at the entry open, and the calendar.

Not yet known: the episode count, and whether J-Quants' terms for individuals cover this use and any sharing of files on a public branch.

## Candidate 3: Europe large caps, 1999 to 2026

- Volatility index: VSTOXX, with daily history from 1999-01-04 published by STOXX.
- Membership: STOXX posts historical component-change files for 2000 to 2015. Full composition history needs a licence.
- Prices with delisted names: none identified. Massive is US only and Norgate lists no European stocks.

Evidence value: 1999 to 2006 is new time; the rest coincides with the used window. Lowest feasibility: several exchanges, calendars and currencies, and no price source yet.

## Considered and set aside

- More US names in 2007 to 2026 (S&P 500, small caps): the same episodes, so not a substitute. Still worth having for other questions; see `../HANDOFF_DATA_TASKS.md`.
- S&P 500, 1990 to 2004, daily: same years as candidate 1 with five times the names. It sits on A-hist, the binding window of prereg-20261205, so the overlap problem is sharper. A possible second universe later.

## What a pooled design could deliver

Clusters would have to be calendar stress periods pooled across markets: a global shock is one cluster however many markets it hits.

- Candidate 1 adds 18 periods before 2007.
- Candidates 2 and 3 add entries from new stocks to the periods after 2007, and a few local periods.
- That is of the order of 30 to 50 clusters. The precision tables give 72% (base) and 50% (harsher) for +1% at 30 episodes and 1,300 entries.

This rests on the edge being the same size in every market, which nobody knows. A market where it is absent would dilute the pooled estimate.

## Proposed sequence

Stage 0, no returns, a matter of days:
1. Ray decides the prereg-20261205 overlap, and whether to license pre-2003 US data.
2. A keyed agent runs a coverage probe for candidate 1: member-sessions from 1989-10 to 2006-12 that have a bar, by year, with the uncovered names. Below 95% the leg is void, the same integrity rule as prereg-20261205 section 5.2.
3. A keyed agent saves Nikkei VI and VSTOXX closes and runs `vol_episodes.py` with `--share 0.1769`. Episode counts only.
4. Claude drafts the Track B pre-registration: the rule unchanged; primary estimand the next-open, one-position-per-ticker entry against matched controls, as in v1.3; the v1.3 test with calendar stress periods as clusters; one read; two independent engines that must agree before any number is posted.

Stage 1: review by Codex and ChatGPT, Ray's approval, hash.
Stage 2: run once, post once.

## Limits of this assessment

- Vendor facts come from public pages read on 2026-12-21. Depth, price and licence terms were not confirmed with any vendor.
- Entry counts and power figures are read across from the used window and from synthetic outcomes.
- Episode counts for Japan and Europe are unknown until the index series are in hand.
- A replication on history is still history. It can show the rule held in data chosen and frozen in advance. It cannot show the rule will hold.

## Files

- `vol_episodes.py`: episode counter for any volatility index file. Index levels only.
- `vix_1990_2006_stdout.txt`: its output for VIX, 1990-01-02 to 2006-12-29, threshold 25.

Run: `python3 vol_episodes.py vix-daily.csv 19900102 20061229 --thr 25`

## Sources

- Cboe VIX daily closes: https://github.com/datasets/finance-vix
- Massive history depth: https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-polygon-have
- Norgate data content: https://norgatedata.com/data-content-tables.php and https://norgatedata.com/data-package-faq.php
- Sharadar and AlgoSeek coverage as listed by QuantRocket and QuantConnect: https://quantrocket.com/data and https://quantconnect.com/data/algoseek-us-equities
- Siblis Research: https://siblisresearch.com/data/historical-component-changes/
- Nikkei 225 VI profile: https://indexes.nikkei.co.jp/en/nkave/index/profile?cid=2&idx=nk225vi
- Nikkei 225 component change history: https://indexes.nikkei.co.jp/nkave/archives/file/history_of_nikkei_stock_average_component_changes_en.pdf
- J-Quants data periods: https://jpx-jquants.com/en/spec/data-spec
- VSTOXX factsheet: https://www.stoxx.com/documents/stoxxnet/Documents/Indices/Factsheets/2023/August/V2TX.pdf
- STOXX legacy reports (component-change files): https://www.stoxx.com/dax-legacy-reports
- Nagel, "Evaporating Liquidity", Review of Financial Studies 25(7), 2012: https://www.nber.org/papers/w17653
- prereg-20261205: `../../prereg-20261205/PREREG.md`
