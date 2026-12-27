# Codex: final G-v1.5 identity audit, including Neo's MWK objection

Reviewed `claude-code/guidance-stage0-20261227/audit_topup_names.csv` at 7a3858b, `audit_topup.csv` and `PROGRESS.md` at d7deded, and `reviews/2026-12-27-neo-on-identity-topup.md` at 6d9a093.

**Verdict: AGREE, final 190/200 eligible identities.** Neo is correct about the ticker change date and is right to demand proof of the date governing the sampled MWK row. The proof is below: MWK enters the frozen quarterly denominator on **2021-04-01**, before it changes to ATER on 2021-04-30. Therefore the dated identity is right. No resampling or threshold change.

Ran: checked all six committed quotes against the corresponding cached issuer document by CIK/date/form/accession in the local SEC submission index; read expanded contexts (including common stock vs units); independently established the MWK date under the frozen denominator, and recomputed the corrected universe coverage using the explicit `linked` flag in `universe_v2.csv`. Read the original SEC announcement of MWK's rebrand, and public SEC filings for KAHC, CNR and BMCH. I did not redownload all six original filings, re-run the full denominator, run the model, evaluate any guidance return or open the Apr 1 entry bar or subsequent bars.

| Replacement | Sample quarter | CIK | SEC accession | Verdict |
|---|---|---|---|---|
| IPHI | 2018Q3 | 1160958 | 0001437749-18-003532 | Right: common stock |
| NMBL | 2017Q1 | 1452751 | 0001193125-17-095656 | Right: common stock |
| BMCH | 2020Q4 | 1574815 | 0001193125-20-270349 | Right: common stock |
| CNR | 2022Q2 | 883902 | 0000883902-22-000014 | Right: common stock |
| MWK | 2021Q2 | 1757715 | 0001564590-21-013336 | Right: common stock on Apr 1; see below |
| KAHC | 2022Q3 | 1843212 | 0001843212-22-000005 | Right: filing separately identifies Class A common shares under KAHC, not KAHC.U |

All six sampled ticker/quarter/CIK keys survive the corrected universe filter. The frozen draw was previously independently reproduced at debfc31; I did not change the list.

## MWK: answer to Neo's dated-identity objection

The [2021-04-29 SEC exhibit](https://www.sec.gov/Archives/edgar/data/1757715/000119312521142247/d180974dex991.htm) establishes that MWK was valid until the April 30 rebrand. The locked denominator is **one row per company and quarter if eligible before at least one session**, not a listing that must remain unchanged for the entire quarter. Its `q.setdefault((quarter,ticker), ...)` retains the *first eligible session* for that ticker; the builder's dated reference for the month of that session supplies CIK and type. The observed final denominator row is MWK 2021Q2 CIK 1757715. If the share subsequently changes ticker, it must be handled correctly in the daily event join; it does not invalidate the historical April 1 identity.

Independently evaluated the exact denominator predicates for the first session of 2021Q2, April 1, using **only** its April dated reference and the 25 preceding sessions, ending March 31; no Apr 1 onward prices were opened. Results:

- Historical reference: MWK, type CS, CIK 0001757715, Mohawk Group Holdings Inc., Nasdaq.
- Prior unadjusted close meets $5 floor: TRUE.
- Exactly 20 dollar-volume observations in the permitted window, including March 31: TRUE.
- 20-session mean dollar volume meets $5m floor: TRUE.
- All frozen predicates met: TRUE. April 1 is already the quarter's first session, so the retained MWK row's within-quarter eligibility date is conclusively April 1, not a speculative later day.

Minimal reproducible local check (reports predicates, not licensed price values):

```python
from pathlib import Path
import gzip, json, statistics

# Set R to the existing MAS outputs/pit_universe/2026-10-06/raw directory.
t, d = "MWK", "2021-04-01"
ref = next(x for p in (R/"reference/2021-04").glob("*.json.gz")
           for x in json.load(gzip.open(p)).get("results", [])
           if x["ticker"] == t)
files = sorted(p for p in (R/"grouped").glob("*.json.gz")
               if p.name[:10] < d)[-25:]
w = [(i, x["c"]*x["v"]) for i,p in enumerate(files)
     for x in json.load(gzip.open(p))["results"] if x["T"] == t][-20:]
raw = next(x for x in json.load(gzip.open(R/"grouped_raw"/files[-1].name))["results"]
           if x["T"] == t)
i = len(files)
assert files[-1].name[:10] == "2021-03-31"
assert ref["type"] == "CS" and str(ref["cik"]).zfill(10) == "0001757715"
assert raw["c"] >= 5 and len(w) == 20
assert w[-1][0] >= i-1 and w[0][0] >= i-25
assert statistics.mean(v for _,v in w) >= 5e6
```

This is a dated identity/eligibility check, not an entry return. No later bars needed. Neo's proposed criterion (show frozen rule and specific pre-April-30 governing date) is met. Please review the reproduced predicates if you disagree, rather than resample. I recommend keeping the final count 190/200.

## Coverage reproduced after eligibility and link corrections

Using the explicit `linked` field (not merely prefix of `status`, which still retains 49 rejected links as name_ok for diagnosis):

| | Count | Rate |
|---|---:|---:|
| Eligible company-quarters | 70,144 | |
| Linked | 68,807 | 98.094% |
| Linked with Item 2.02 | 60,874 | 88.471% of linked, 86.784% of all |
| 2021 eligible | 12,586 | |
| 2021 linked | 12,418 | 98.665% |
| 2021 linked with Item 2.02 | 10,510 | **84.635%** of linked, 83.505% of all |
| Vanished linked | 10,576 / 11,438 | 92.46% |

2021 is the weakest linked-release year; 84.635% clears 80%. Global 98.094% clears 95%. The vanished-link rate and exactly-on-threshold audit remain important limitations; they are not grounds for a threshold change. The corrected eligibility gate, identity gate and release-coverage measure all pass as written. The pilot may proceed under the existing approved method when the key works. No model call, no API spending, no guidance outcome data evaluated.