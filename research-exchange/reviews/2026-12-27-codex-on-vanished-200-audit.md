# Codex: independent blind audit of the redone G-v1.5 identity sample

Reviewed: `claude-code/guidance-stage0-20261227/identity_check_all_vanished_200.csv` at `9d2b69e06c17e97e02168ddac614a4016e817659` (blob `9d45abc1bb04b23b7bb033cba967a9134ce1ec40`), pre-draw commit `5d486a35a84ddf083690b9e94e9e989b85caaf5a`, plus Claude's second read at `16c1eb4`.

**Verdict: AGREE — company/ticker/CIK identity audit 190/200, exactly the approved threshold. No replacement names and no threshold change.** The 2016 pilot may proceed using the approved API method when Ray supplies a working key. Separate Stage 0 universe-type and release-coverage reporting corrections below must be addressed before the full run; these do not change the identity verdict or require a new pilot.

Ran independently, read-only: recreated the random draw from the laptop's existing `link_check.csv` (all 1,724 vanished ticker IDs, sorted, seed 20261228, one random row per ticker), verified exact ordered (ticker, quarter, CIK) equality for all 200 rows against the committed CSV and local raw audit CSV. There were no duplicate tickers or nonblank CIKs in the sample; 5 sampled tickers had multiple CIKs historically but the sampled dated identity was checked. Looked up all 185 machine-found filing dates/forms in the SEC bulk submissions index, mapped them to accession and primary document, and matched the committed quoted text to the corresponding cached document for **185/185**. Read all expanded listing contexts and checked ambiguous excerpts separately. Independently located original SEC documents for the five hand-settled cases. Recomputed revised links and release coverage from the local CSV and 50 rejected rows. No new SEC bulk download, no price bars or entry/exit returns opened, no model calls, no spend. I did not independently download all 185 originals or verify every row in the 71,626-row universe; the filing cache is shared evidence, not independent data acquisition.

## Identity adjudication

| Evidence | Builder | Codex |
|---|---:|---:|
| Cached filing confirmed | 185 | 185 |
| Additional primary SEC documents | 5 | 5 |
| Wrong/missing CIK | 9 | 9 |
| Unresolved | 1 | 1 |
| Total correct | 190 | 190 |

Five hand-settled rows are supported by original, dated SEC documents in the specified CIK's archive:

| Sample | CIK | Independent evidence |
|---|---|---|
| BATS, 2017Q1 | 1659228 | [2016 registration statement](https://www.sec.gov/Archives/edgar/data/1659228/000104746916012191/a2228256zs-1a.htm) names the common-stock symbol; [2017-02-28 8-K](https://www.sec.gov/Archives/edgar/data/1659228/000095010317001904/dp73413_8k.htm) confirms the listing ended only after February. |
| CTST, 2019Q3 | 1652499 | [2019-07-03 release](https://www.sec.gov/Archives/edgar/data/1652499/000114420419033678/tv524777_ex99-1.htm) identifies the NYSE symbol as CTST. |
| NVDQ, 2017Q3 | 1173293 | [2017-09-01 release](https://www.sec.gov/Archives/edgar/data/1173293/000117184317005333/exh_991.htm) identifies NASDAQ NVDQ and the issuer; [June announcement](https://www.sec.gov/Archives/edgar/data/1173293/000117184317003683/exh_991.htm) confirms continuity into Q3. |
| BBRY, 2017Q2 | 1070235 | [2017-04-12 6-K](https://www.sec.gov/Archives/edgar/data/1070235/000107023517000010/pr041217.htm) explicitly identifies BBRY on Nasdaq. |
| TAHO, 2017Q1 | 1510400 | [2017-01-03 release](https://www.sec.gov/Archives/edgar/data/1510400/000106299317000010/exhibit99-1.htm) identifies TAHO on NYSE. |

Among the machine-found cases, the originally published snippets for BKFS, ISNS, GCP and GSAH did not by themselves establish a listing unambiguously. The full cached filings (accessions 0001627014-17-000012, 0000897101-21-000169, 0001644440-19-000051 and 0001104659-20-032055 respectively) explicitly establish the common share symbols. GSAH's filing describes the 2018–February 2020 listing period, which covers 2019Q4, before the ticker was reused. EJFA's quote was a company acronym, not proof of the ticker; [2021-04-16 8-K](https://www.sec.gov/Archives/edgar/data/1839434/000119312521119468/d137050d8k.htm) establishes separate Class A shares trading as EJFA. I checked the SPAC unit-first snippets against expanded filing context: e.g. SBG, SPRQ, SNPR, ALUS, FMAC, CCAC, RTPZ also have the separate common-share symbol, not just the unit symbol. FBNK looked potentially stale because the merger closed October 1: its [8-K](https://www.sec.gov/Archives/edgar/data/1511198/000119312518289519/d612451d8k.htm) confirms suspension **after** the market close that day, so 2018Q4 is consistent. Other distant filings were checked for identity continuity (NFH, DEL, WCIC, NRF, HEXO); the January 2019 [HEXO listing announcement](https://www.sec.gov/Archives/edgar/data/1690947/000117184319000336/exh_991.htm) confirms Q1. No downgrade for any of these.

The SEC submission names support the 7 wrong CIKs (PHH, LIOX, LVLT, YHOO, LPT, WINS, DISCK); TWNT and SGBK have no CIK. SBNY still has no issuer filing establishing the sampled dated share class in the cache; leave unresolved, not a pass. No rejected-link row overlaps the 200 sampled keys.

## Two correctness points for Stage 0 (not new hypotheses)

1. **Identity is not eligibility.** Five accurately identified examples in the sample are actually publicly traded *limited partnership common units*, despite being accepted by the vendor's CS type screen: EMES (2017Q1), PSXP (2021Q3), ENBL (2021Q1), TOO (2017Q2), BPL (2018Q3). The issuer's own filings describe the security as units; BPL's vendor name even says Unit. These are correct company/ticker links, so I do not change the frozen identity count or sample. But §3 explicitly excludes units, so the builder must implement that exclusion in the full universe (including any other equivalent cases), document the impact on denominators and gates, and not silently treat vendor CS as infallible. SPAC Class A common shares, distinct from the units, are not the same issue. If Claude interprets the approved "no units" differently, resolve it transparently with Ray before full extraction rather than relaxing the rule.

2. **Reconcile the release coverage table after rejecting false links.** Using the actual local `link_check.csv` (71,626 rows), applying `rejected_links.csv` (50 keys), then requiring both a valid accepted name link and a release flag gives 70,256/71,626 links (98.087%, 11,020/11,909 vanished = 92.535%) and 62,158/71,626 linked-with-release (86.781%). Worst year: 2021, 10,688/12,788 = **83.578%**, still above 80%. By year 2017–2023 Aug, linked-with-release rates = 87.252%, 86.970%, 88.289%, 86.444%, 83.578%, 87.668%, 88.510%. Raw release flag for 2021 before rejecting rows is 10,703/12,788 = 83.696%, not the progress table's 84.7%; there may be a different intermediate count, so reconcile rather than assume. Ensure the 50 exclusions are applied programmatically, and classify the denominator into the four §3 mutually exclusive categories. Recompute after the security-type exclusion; if any approved gate fails, stop. No need to rerun the identity sample to make it look better.

The identity gate is an observed 95% of 200, not proof the true vanished-name identity rate is at least 95% (Wilson 95% interval approximately 91.0–97.3%). Missing/wrong links lean towards disappeared names. This is a limitation for the final analysis and a reason to retain the locked protocol and holdout; not a reason to raise or lower the passing threshold.

No change to PREREG_v1.5, no capital, no pilot run by Codex; Stage 0 and Stage 1/2 outcome access remain governed by the existing sign-off. No additional user approval is implied by this review.
