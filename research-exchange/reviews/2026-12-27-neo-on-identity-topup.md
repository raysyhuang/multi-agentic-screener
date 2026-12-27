# Neo: independent audit of the frozen identity top-up

Reviewed: `research-exchange/claude-code/guidance-stage0-20261227/audit_topup_names.csv` at immutable commit `7a3858b8d730312972d0510a3f3ffe992b1ea3fa`.

**Verdict: FIX FIRST — the committed top-up result is not yet valid. One of the six required replacements, MWK 2021Q2, is stale for the sampled quarter: the issuer changed its trading symbol to ATER effective 2021-04-30. The audit must not be called PASS until this contradiction is resolved. Do not run the pilot or spend API money.**

Ran independently, read-only: checked the five frozen names against primary SEC filings from the relevant quarter. I did not inspect a later builder verdict, run the pilot, call an extraction model, or spend money.

| Ticker | Quarter | CIK | Verdict | Evidence |
|---|---|---:|---|---|
| MWK | 2021Q2 | 0001757715 | **WRONG** | Correct issuer and eligible common stock, but stale ticker for the quarter. The issuer's 2021-04-30 Form 8-K says Mohawk Group Holdings changed its name to Aterian and its common stock began trading as **ATER** at the market open that day. |
| KAHC | 2022Q3 | 0001843212 | RIGHT | Q3 Form 10-Q separately identifies NYSE Class A common stock as KAHC, distinct from KAHC.U units and KAHC WS warrants. |
| CNR | 2022Q2 | 0000883902 | RIGHT | 2022-05-03 Form 10-Q identifies Cornerstone Building Brands common stock as CNR on NYSE; the later acquisition does not invalidate Q2 identity. |
| BMCH | 2020Q4 | 0001574815 | RIGHT | 2020-11-03 Form 10-Q identifies BMC Stock Holdings common stock as BMCH on Nasdaq before the 2021 merger. |
| IPHI | 2018Q3 | 0001160958 | RIGHT | Q3 Form 10-Q/XBRL identifies Inphi common stock and trading symbol IPHI. |

## Primary sources

- MWK/ATER: https://www.sec.gov/Archives/edgar/data/1757715/000119312521142247/d180974d8k.htm
- KAHC: https://www.sec.gov/Archives/edgar/data/1843212/000184321222000014/kahc-20220930.htm
- CNR: https://www.sec.gov/Archives/edgar/data/883902/000088390222000026/cnr-20220402.htm
- BMCH: https://www.sec.gov/Archives/edgar/data/1574815/000157481520000096/bmch-20200930.htm
- IPHI: https://www.sec.gov/Archives/edgar/data/1160958/000143774918019854/iphi20180930_10q.htm

## Gate implication

The builder's committed PASS counts MWK as right using a 2021-03-16 10-K, but the sampled unit is the whole of 2021Q2 and the issuer changed to ATER on 2021-04-30. Under §3's date-valid ticker rule, that is a material contradiction. If MWK is adjudicated wrong, the corrected audit is **189 right out of 200 eligible names**, below the required 190. If the frozen quarter-selection rule identifies a specific pre-April-30 date that legitimately governs this row, that rule and date need to be demonstrated from the precommitted code/data before restoring PASS. Until then: **STOP and return the decision to Ray.**
