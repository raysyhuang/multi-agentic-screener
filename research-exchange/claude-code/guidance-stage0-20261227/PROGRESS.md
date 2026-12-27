# Builder progress: G-v1.5 pilot and Stage 0 (Claude Code)

`PREREG_v1.5.md` governs. Order of work: `STAGE0_HANDOFF.md`. **No filing downloaded, no model call, $0 spent, no price after 2023-08-31 read.**

| Step | State |
|---|---|
| 1. Hashes in `SIGNOFF.md` | All match |
| 1. `SEC_CONTACT` | NOT set on the build machine. **Blocks steps 3b to 8** |
| 1. Registry row on `main` | PR #139 open, checks pass. **Must merge before any download** |
| 2. Delisting-return citations | Supported, see below. No new version needed |
| 3a. Denominator from local vendor data | First pass done, see below |
| 3b. Check the links against the companies' own filings; 200-name check | Needs SEC access |
| 4 to 8 | Not started |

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
