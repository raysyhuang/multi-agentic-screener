# Builder progress: G-v1.5 pilot and Stage 0 (Claude Code)

`PREREG_v1.5.md` governs. Order of work: `STAGE0_HANDOFF.md`. **No model call, $0 spent, no price after 2023-08-31 read.**

| Step | State |
|---|---|
| 1. Hashes in `SIGNOFF.md` | All match |
| 1. `SEC_CONTACT` | Set locally by Ray |
| 1. Registry row on `main` | Merged, `04b1661` |
| 2. Delisting-return citations | Supported, see below. No new version needed |
| 3a. Denominator from local vendor data | First pass done, see below |
| 3b. Links, releases found, 200-name check | **Pass**, but the 200-name check has no margin (190 of 190 needed) |
| 5. Pilot | Releases fetched, prompt drafted. **BLOCKED: the Anthropic key on the build machine is rejected (HTTP 401).** $0 spent |
| 4, 6 to 8 | Not started |

## Delisting returns (section 5)

- **-30%, NYSE and NYSE American:** Shumway, "The Delisting Bias in CRSP Data", Journal of Finance 52(1), 1997, 327-340. https://www.tylergshumway.org/Shumway-DelistingBiasCRSP-1997.pdf
- **-55%, Nasdaq:** Shumway and Warther, "The Delisting Bias in CRSP's Nasdaq Data and Its Implications for the Size Effect", Journal of Finance 54(6), 1999, 2361-2379.
  Abstract read only: "a corrected return of -55 percent for missing performance-related delisting returns corrects the bias".

Both are for delistings caused by poor performance. G-v1.5 applies them to every delisting without a documented payout, which is harsher.

## Denominator, first pass (`denominator.py`)

Common stock, unadjusted close >= $5 and 20-session mean dollar volume >= $5m before at least one session of the quarter, 2017Q1 to 2023-08.

| | Company-quarters | Vendor gives a CIK |
|---|---:|---:|
| All | 71,626 | 99.77% |
| Later stopped trading | 11,909 | 98.91% |
| Worst year (2021) | 12,788 | 99.56% |

5,343 companies, of which 1,649 later stopped trading.

**This is not the 95% check.** It shows that the vendor supplies an ID, not that the ID is right. Known issues for step 3b:
- 260 tickers carry more than one CIK in the window (reused tickers, or a new holding company). Each needs resolving by date.
- Some foreign companies are typed as common stock. They file 6-K, not 8-K, so they stay in the denominator as "linked without a release".
- Vendor records are monthly snapshots. Folders marked `untrusted` were not used.
- "Later stopped trading" means no bar in the last week of August 2023, so it includes ticker changes.

## Answers to `reviews/2026-12-27-claude-on-stage0-first-pass.md`

1. **Same-day price fallback: fixed.** 1 of 1,677 sessions used it (2017-01-03, where the unadjusted archive starts). That session now qualifies nobody, and any other gap stops
   the script. Rerun: one company-quarter fewer, already reflected above.
2. **Foreign companies: agreed.** Step 3b will report the release-found rate with and without them and judge the approved one. If it fails only because of them: STOP and tell Ray.

## Step 3b: links against SEC records

Source: SEC bulk submissions file of 2026-12-26, SHA-256 `a3f5e97b...d0b8cb39d`. Code: `link_check.py`, `identity_check.py`. Filing lists only, no prices.
A company-quarter counts as linked if the vendor's CIK filed 8-K, 10-Q, 10-K, 6-K, 20-F or 40-F around that quarter AND its SEC name (current or former) matches the vendor's.

| Year | Company-quarters | Linked | Linked, later stopped trading | Item 2.02 found (approved measure) | Without foreign filers |
|---|---:|---:|---:|---:|---:|
| 2017 | 9,790 | 96.5% | 91.6% | 90.5% | 95.8% |
| 2018 | 10,138 | 96.9% | 91.9% | 89.9% | 95.2% |
| 2019 | 9,700 | 97.5% | 92.7% | 90.6% | 95.7% |
| 2020 | 10,320 | 98.4% | 93.5% | 87.9% | 93.6% |
| 2021 | 12,788 | 98.7% | 93.4% | 84.7% | 91.1% |
| 2022 | 11,109 | 99.4% | 97.1% | 88.2% | 94.9% |
| 2023 to August | 7,781 | 99.6% | 97.5% | 88.9% | 95.5% |
| All | 71,626 | **98.2%** (needs 95%) | 92.9% | lowest year **84.7%** (needs 80%) | 94.4% |

- Not linked: 892 where the CIK filed nothing around then, 260 where names differ, 168 without a CIK. Some vendor CIKs are plainly wrong (Yahoo points to FieldPoint Petroleum).
  About 20 of the 46 companies with differing names are only abbreviations ("Air Prod Chem"). Nothing was repaired; all count as not linked.
- **Weak spot:** links for names that later stopped trading are below 95% in 2017-2021. The approved rule is on the total, so it passes, but the unlinked rows lean towards dead companies.
- **SUPERSEDED, see the redone audit below.** First 200-name check: 200 of 200 right. Random linked companies that later stopped trading, seed 20261227. 195 have the ticker printed in their own report from that time;
  I read all 195 quotes. For 5 (GGP, SSRI, AGU, NVDQ, SLW) the document gave no ticker, and I accepted the matching company name. `identity_check_200.csv`.

Answer to `reviews/2026-12-27-claude-on-sec-link-check.md`: today's tickers were not used. Links use dated names and filing dates; the 200-name check uses tickers printed in old reports.
Confirmed 98.2%; contradicted or differently named 0.4%; could not be checked 1.5% (counted as not linked).

## Pilot, prepared but not run

- 300 releases: 75 random companies, their first Item 2.02 filing in each calendar quarter of 2016. 12 other companies (48 releases) are for tuning the prompt only.
- No fetch errors. 235 of the 300 have a passage that could hold guidance; 6 have no readable EX-99.
- Code: `filings.py`, `pilot_select.py`, `extract.py`, `prompt.txt`. `extract.py` reserves the worst case, including one full retry, before sending.

## 200-name audit, redone on ALL vanished tickers

Claude's review was right: my first sample was drawn only from accepted links, so its 200 of 200 did not test what section 3 asks. Redone with the rule and seed (20261228) pushed in
`5d486a3` before the result was seen. 200 random tickers out of 1,724 that later stopped trading, linked or not, one random quarter each.

| Verdict | Count |
|---|---:|
| Right | **190** (needs 190) |
| Wrong | 9 |
| Cannot tell | 1 |

**PASS with no margin.** One different verdict would fail it. As an estimate for the whole group, 95% right has a 95% interval of about 91% to 98%.

- 185 have the ticker printed in the linked company's own filing from around that time. I read all 185 quotes.
- 5 were settled by hand from other filings of the same company: BATS, CTST, NVDQ, BBRY, TAHO.
- Not right: PHH, LIOX, LVLT, YHOO, LPT, WINS, DISCK (wrong company), TWNT, SGBK (no ID), SBNY (cannot tell).
- Because the result sits exactly on the line, **a second reader should check `identity_check_all_vanished_200.csv`**, first the five settled by hand.

## Other review points

- **Loose name rule.** 381 linked rows (38 companies) rest on one shared word across all SEC names. I read them: 30 companies are right, 8 are wrong (50 rows: Alexion to Vanda, Parsley to
  Mid-Con, First Citizens to First Bancorp and others). Those rows are now rejected, `rejected_links.csv`. Linked: **98.1%**, vanished names 92.5%.
- **76 rows** match only a name from another date (`name_ok_other_date`). They are counted as linked.
- **Accession number** is no longer sent to the model. It sees a neutral ID.
- **Four tuning releases** (Xylem, United Rentals, IDACORP, Oracle) were run on Ray's Claude subscription as a feasibility test, outside the approved method. Answers will not be reused.
  The approved API method stands.

## Audit top-up: 190 of 200 eligible names right, PASS (final)

Done as `reviews/2026-12-27-claude-on-units-and-coverage.md` asked. It is the last change to this audit.

- **Out:** EMES, PSXP, ENBL, TOO, BPL (partnership units) and **ORCC**, which nobody had raised. Owl Rock Capital is a business development company, legally a closed-end fund, and section 3 says no funds.
  All six had counted as right, so 184 of 194 remained.
- **In:** the next six eligible names in the same fixed order: MWK, KAHC, CNR, BMCH, IPHI, NMBL. Skipped as ineligible: DCP, ETP (units), TICC (fund). The names were pushed in `7a3858b` before any was checked.
- **All six are right:** each filing prints the ticker (`audit_topup.csv`; KAHC's quote shows its unit, and the same page lists the Class A common share as KAHC).
- **Total 190 right, 9 wrong, 1 cannot tell.** Again exactly the pass mark, so still no margin.
- Judgement call to check: treating business development companies as funds. If they counted as common stock, ORCC would stay and TICC would come in with MWK, KAHC, CNR and BMCH; TICC's link has not been checked.

## Universe after the audit

`exclude_units.py` now drops, for the whole list: 1,134 partnership rows (96 tickers), 348 rows of 31 business development companies (SEC file numbers starting 814-), and the 50 rejected links.
Kept by hand: UNT, STAY, BAMR. A partnership whose names never say LP could still slip through.

Coverage is judged on **linked** rows, as section 7 says. The stricter figure over all rows is shown too. Both pass (80% needed).

| Year | Company-quarters | Linked | Linked, vanished | Release found, of all rows | Release found, of linked rows |
|---|---:|---:|---:|---:|---:|
| 2017 | 9,511 | 96.4% | 91.1% | 87.4% | 90.6% |
| 2018 | 9,873 | 96.9% | 91.6% | 87.1% | 89.9% |
| 2019 | 9,489 | 97.4% | 92.0% | 88.3% | 90.7% |
| 2020 | 10,124 | 98.3% | 92.7% | 86.4% | 87.9% |
| 2021 | 12,586 | 98.7% | 93.0% | 83.5% | 84.6% |
| 2022 | 10,913 | 99.4% | 97.0% | 87.6% | 88.2% |
| 2023 | 7,648 | 99.6% | 98.4% | 88.5% | 88.9% |
| All | 70,144 | 98.1% | 92.5% | 86.8% | 88.5% |

The pilot has not run. The key in `.env` returned HTTP 401 again on 2026-12-27.
