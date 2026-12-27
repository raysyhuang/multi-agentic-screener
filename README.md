# MAS

One job a day, after the US close. Two rules. Paper only: there is no broker code here.

**1. Core.** Hold QQQ, sized to its recent volatility.

    QQQ share = min(100%, 15% / 20-day volatility)      rest in cash
    act only if the share moves by more than 10 points, at the next open

**2. Washout watchlist.** If VIX closes at 25 or more, list Nasdaq-100 stocks that fell 2.5 sigma in 5 sessions.
Paper entry next open, exit at the tenth close. Observation, not a recommendation.

The core lowers risk. It has not beaten QQQ's return, and is not expected to. The washout list has not shown an edge over
QQQ. Evidence and limits: [docs/REDESIGN_2026-12-27.md](docs/REDESIGN_2026-12-27.md).

## The message

    MAS PAPER · close of Mon 02 Mar 2026

    CORE: change to 80% QQQ, 20% cash at the open on Tue 03 Mar
    Why: QQQ 20-day volatility 18.8%, limit 15%

    WASHOUT: off. VIX 17.0 is below 25

(Example values.) If the job fails, a separate alert says so. Silence is never "no trade".

## Where things are

| Path | What |
|---|---|
| `src/core/rules.py` | Both rules and every number in them |
| `src/core/run.py` | The daily job |
| `src/core/data.py`, `ledger.py` | Prices in, append-only CSV out |
| `ledger` branch | `core_decisions`, `core_nav`, `washout_signals`, `washout_results` |
| `docs/research_registry.md` | Every idea tested and its verdict. Read before proposing one |
| `src/backtest`, `src/research`, `scripts/pit_*` | Research tools |

## Run it

    pip install -e ".[dev]"
    cp .env.example .env          # Polygon and FMP keys; Telegram is optional
    python -m src.core.run --no-send
    pytest

On GitHub: `.github/workflows/daily.yml`, using the repository secrets `POLYGON_API_KEY`, `FMP_API_KEY`,
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

Research and paper trading only. Not investment advice.
