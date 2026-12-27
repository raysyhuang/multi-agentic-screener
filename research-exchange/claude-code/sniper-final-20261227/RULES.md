# Final sniper backtest: rules (written before any return was computed)

policy_id `SNIPER-FINAL-v1`. Approved by Ray in chat 2026-12-27 ("yes, write the rules and run the sniper backtest"). One run. Builder: Claude Code.

**Question.** On a stock list that includes dead companies, with realistic fills, do sniper's picks beat similar volatile stocks and make money?

**Known before writing.** Sniper lost money live (shadow -1.95% a trade, IBKR -0.74%). Old backtests on large caps showed about +0.27% to +0.54%. This is a check of a known strategy, not a fresh discovery.

## Two arms, because production had a bug
`score_sniper` reads column `BBB_20_2.0`. The installed pandas-ta names it `BBB_20_2.0_2.0`, so the squeeze component (30% of the score) silently stayed at a neutral 50.
Live evidence: the highest of 185 stored live candidate scores is 110.5, exactly the maximum possible with the component stuck at 50.
- **LIVE**: squeeze fixed at 50, as it ran.
- **DESIGN**: squeeze computed as written.

Two arms, so every interval is 97.5% (Bonferroni). No other variant will be run.

## Data
- `outputs/pit_universe/2026-10-06`: all US stocks daily, 2017-01-03 to 2026-10-05, dead companies included. Signals from 2017-01-03; last signal leaves room for a full hold.
- This vintage is formally HALTED, mainly because market cap is unknown for up to 26% of names. Unknown caps are therefore **kept**, not dropped: dropping them would favour survivors.
- A gap of more than 10 sessions in a ticker starts a new history. 200 bars of unbroken history needed.
- Returns are price only, for picks, controls and SPY alike.

## Frozen strategy (archive/mas-pre-redesign-2026-12-27)
- Pool on day T: point-in-time NYSE/Nasdaq common stock or ADR, unadjusted close > $5, volume > 500k, cap > $300M or unknown, dollar volume >= $10M.
- `filter_by_ohlcv`: no daily move above 50% in 206 bars; no move near a split ratio (0.50, 0.333, 0.25, 0.20, each +/- 0.05) in 30 bars; 20-day dollar volume >= $2M.
- ATR% >= 5, 20-day volume >= 500k, raw score >= 70. Regime from the archived classifier (SPY, QQQ, VIX, 10y-2y, breadth). No trades in bear.
- No earnings within 8 calendar days after T. Dates are SEC 8-K Item 2.02 filings; names without any pass, as live did. Only dates are read. No guidance text or guidance return is touched.
- Entry: next session's open + 0.10%. Exits: archived `walk_exit`, unchanged. Bull stop 2.5 ATR, target close + 3 ATR; choppy stop 0.8 ATR, target close + 2.25 ATR
  (these are what the live code resolves to). Trail 0.5/0.3, time stop day 1 rule, 7 sessions, gap-through fills, 0.10% on exit.
- Same ticker: 5 calendar days cooldown and no overlapping trade. If trading ends mid-hold, exit at the last close less cost; counted and reported.
- Difference from live: no 1,000-ticker cap (it needs market cap). Score ties go to the higher dollar volume.

## Measures
- **Net**: return after costs, each trade equal.
- **Excess**: net minus the mean net of the 20 pool stocks closest in ATR% on the same day that pass every gate except the score, run through the same entry and exits.
- **Book**: 3 slots, a third of equity each, highest score first, 0.75 correlation filter, marked daily.
- Intervals: bootstrap of whole calendar months, 10,000 draws, seed 20261227.

## An arm passes only if ALL hold
1. At least 300 trades.
2. Mean net > 0, and mean excess >= 0.25% with its 97.5% interval above 0.
3. Net and excess both > 0 in 2017-2021 and in 2022-2026.
4. Mean net > SPY's mean return, open of entry day to close of exit day.
5. Net and excess still > 0 without the 10 best trades.
6. Book: positive return and a Sharpe ratio above SPY's over the same days.

Trades beyond +/-50% are listed and checked. If removing bad data flips a verdict, the arm is UNRESOLVED.

**PASS** earns a paper ledger only. **FAIL** closes sniper for good: no retuning on this data. Also reported, with no say in the verdict: 0.25% cost per side, bull and choppy, win rate, exits by reason.

## Before outcomes are opened
The fast signal code must match the archived `score_sniper` on at least 99% of 400 random stock-days. Signal counts may be looked at; returns may not.
