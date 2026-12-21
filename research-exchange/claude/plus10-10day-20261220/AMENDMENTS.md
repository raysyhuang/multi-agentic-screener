# Amendments to SPEC.md (sha256 b7cab849...3cfa), all made before any forward outcome was computed

A1 (2026-12-20, data fix). U1 bars on 2007-06-13 for BBBY, IDXX, NTES, SGEN, SIAL, SIRI, XLNX are vendor
misprints (closes 22.29 / 25.55 / 255.50 / 5.11 / 6.39 that revert fully the next session). They are set to missing.
Found by the data-quality listing of one-day moves, not by any outcome. No general jump-and-revert screen is
applied to U1: the other hits are real 2008 / 2020 / 2023 reversals.

A2 (2026-12-20, bias fix). Price-level filters are removed: "close >= 5" in eligibility and U2 rule (a)
"close < 1.00". All prices are split-adjusted to today, so a price floor would drop the past of names that later
split (AAPL, NVDA, NFLX ...), which is look-ahead. U2 bad-scale series are caught by rules (c), (d), (f).

A3 (2026-12-20, volume basis). Volume conditions V1-V3 are not evaluated for a series in the 60 sessions after a
junction day (rename with unsnapped ratio, zero-return junction), because the share basis of the stitched volume
changes there. Forward windows containing a junction day are excluded for all conditions.

ADDENDUM B1 (2026-12-21, written before outcomes). Test of ChatGPT's ADR20 claim on U1, event dates 2007-01-03..2019-12-31
(outside its 2020-2025 sample). ADR20 = mean of (H-L)/C over t-19..t. Event: ADR20 >= 4%. Controls: 5 nearest same-date members by
log 20-day close-to-close vol (its definition), caliper 0.25, with ADR20 < 4%; repeated with 60-day vol. Outcomes from close of t,
10 sessions: touch +10%, touch -10%, Up10, Dn10, R10, 10/5 bracket target-first, stop-first, P&L. Same block bootstrap.
Reading rule: ADR20 "adds direction" only if the R10 or bracket P&L difference interval excludes zero.

ADDENDUM B2 (2026-12-21, written before outcomes; seen so far: earnings file row counts and missing-time counts only).
Data: research-exchange/codex/earnings-ndx-20261221/earnings.csv @7d8d95c. Renamed keys inherit the successor's rows (lib.py RENAMES).
Covered = key has >= 8 earnings rows. Uncovered keys are excluded from events and controls (they skew to delisted names; reported).
Reaction session: bmo -> first session on/after date; amc -> first session after date; missing time -> ambiguous, never a reaction
session, but both candidate sessions count as "near earnings".
Primary period 2007-01-03..2019-12-31 (outside ChatGPT's sample). 2020-01-02..2026-10-28 reported separately as descriptive.
Controls for N*, D*: 5 nearest same-date covered members by log 60-day vol, caliper 0.25, not a big-move day of the same sign.
 N1 news pop: reaction session and r_t >= +2 sigma_d(t-1).     N2 no-news pop: r_t >= +2 sigma_d(t-1), no earnings within +-2 sessions.
 D1 news drop: reaction session and r_t <= -2 sigma_d(t-1).    D2 no-news drop: same, no earnings within +-2 sessions.
 N1s: N1 with EPS actual > estimate (surprise sign agrees with the pop).
 EW earnings window: 52..62 sessions since the last reaction session (any ADR). Controls: vol-matched as above, not in 40..70.
 SB ChatGPT Strategy B: ADR20 >= 4% and in the 52..62 window. Controls: same-date covered members with ADR20 >= 4%, sessions-since
    outside 40..70, 5 nearest by log ADR20, caliper 0.25.
Outcomes from the close of t, 10 sessions: Up10, Dn10, touch +10%, touch -10%, R10, 10/5 bracket target-first, stop-first, P&L.
Reading rule: an effect counts only if the R10 difference interval excludes zero (bracket P&L as well for SB). Eight tests.
Descriptive only: share of EW/SB events whose next reaction session fell inside t+1..t+10.
