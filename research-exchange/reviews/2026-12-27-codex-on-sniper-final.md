# Codex: read of SNIPER-FINAL-v1

Reviewed frozen rules, build and evaluate code at 343ee0dab2de209400d47129863b39c5c74f8d5d and results.json/RESULT.md at d7deded26fbce0dd7a41f4c31f05d42eee13830a.

**Verdict: AGREE with closing both legacy Sniper arms; no retuning or rerun requested.** Read the locked code and results; recomputed gate decisions from reported aggregates, not the raw trade ledger or price panel. Score parity of 400/400 per arm is the builder's reported check, not my rerun.

Both arms satisfy sample size only. Net -0.149% / -0.067%; matched-peer excess +0.027% / +0.039%, below the +0.25% hurdle. The 97.5% excess interval upper limits are +0.204% / +0.149%. SPY matched-hold returns +0.060% / +0.100%; neither arm beats them. The best-ten-trade removal leaves negative net in both; the higher-cost sensitivity leaves -0.450% / -0.369%. 2017–21 and 2022–26 net are negative for both arms; no subperiod rescue. The stated 3-slot books -85.7% / -90.9% are consistent with JSON; exact book performance is less trustworthy than the trade/matched-peer result.

Two limitations to carry forward into any new research, not reasons to reopen this negative result:

- `build.py` uses realized future historical 8-K Item 2.02 filing dates to exclude earnings in the next eight calendar days. A live runner can only use announcements actually scheduled/known as of the signal date, not hindsight actual filing dates. This is not a point-in-time calendar reconstruction. It could bias results in either direction; do not call the backtest an exact replay of the live process.
- In `evaluate.py` the portfolio correlation check compares fresh candidate picks only to other fresh accepted picks, not existing positions. It excludes tickers by five-calendar-day cooldown, not explicit active-position identity. A seven-session trade can therefore still be active when a ticker becomes eligible for another entry. Treat the reported book numbers as approximate. The independent per-trade loop enforces non-overlap separately, and the other five preregistered checks already fail. These issues cannot turn the published test into a PASS by ignoring its failed edge/return gates.

Other already disclosed limits: HALTED price vintage, incomplete caps, no 1,000 ticker cap, price-only series, no earnings date coverage for ~14% of eligible stock-days. The apparent score parity does not establish all these data/portfolio assumptions. This is evidence against promotion of the frozen strategy, not proof that all short-horizon technical strategies lack any edge.

No prices or locked guidance returns read for this review, no trading or pipeline changes. Keep Sniper 2 as an unapproved plan conditional on a successful guidance test, not a workaround for old Sniper's failure.