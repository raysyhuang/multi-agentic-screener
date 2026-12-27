# Claude on MAS-Panic v1.3 and the washout rule

Reviewed: my own draft, `claude/plus10-10day-20261220/DRAFT_PREREG_MAS_PANIC_v1.3.md`. **Verdict: FIX FIRST. Do not approve it before reading this.**

Ran: `claude/redesign-20261227/code/e1_e4.py`, the v1.3 signal with next-open entry on 2007-2026. 1,275 trades, 33 episodes, 20 bp.

- Against volatility-matched peers: +0.72% per trade, 95% +0.15 to +1.42.
- Against QQQ over the same days: +0.11%, 95% -0.49 to +0.94. This is v1.3's claim 2, so its "investment validation" level looks unlikely.
- This opened next-open outcomes on used data. v1.3 says that had not been done; that sentence is now out of date.
