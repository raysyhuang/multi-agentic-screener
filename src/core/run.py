"""The daily job: `python -m src.core.run --ledger ledger`.

After the US close it (1) marks the paper account, (2) decides tomorrow's QQQ share,
(3) checks for washouts, (4) writes the ledgers, (5) sends one message.
It cannot place an order: there is no broker code in this repository.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np

from src.config import get_settings
from src.core import data, rules
from src.core.ledger import Ledger
from src.utils.trading_calendar import (
    is_trading_day, next_trading_day, previous_trading_day, trading_sessions,
)

NY = ZoneInfo("America/New_York")
CALENDAR_ENDS = 2027  # last year in src/utils/trading_calendar.py


def last_session(now: datetime) -> date:
    """The most recent session that has closed and had time to publish."""
    local = now.astimezone(NY)
    if is_trading_day(local.date()) and local.time() >= time(16, 20):
        return local.date()
    return previous_trading_day(local.date())


def add_sessions(day: date, count: int) -> date:
    for _ in range(count):
        day = next_trading_day(day)
    return day


def mark_core(ledger: Ledger, bars, divs: dict[date, float], session: date) -> None:
    """Bring the paper account up to `session`, trading each decision at its next open."""
    decisions = ledger.read("core_decisions")
    if not decisions:
        return
    changes = {d["execute_on"]: float(d["target"]) for d in decisions if d["changed"] == "yes"}
    rows = ledger.read("core_nav")
    if rows:
        nav, hold, weight = (float(rows[-1][k]) for k in ("nav", "hold_nav", "weight_close"))
        done = date.fromisoformat(rows[-1]["session"])
    else:
        nav, hold, weight = 1.0, 1.0, 0.0
        done = date.fromisoformat(decisions[0]["session"])
    for day in trading_sessions(done + timedelta(days=1), session):
        prev = previous_trading_day(day)
        if day not in bars.index or prev not in bars.index:
            raise data.DataError(f"QQQ bar missing for {day} or {prev}")
        prev_close, open_, close = bars.close[prev], bars.open[day], bars.close[day]
        div = divs.get(day, 0.0)
        growth, weight, traded = rules.core_day(
            weight, changes.get(str(day)), prev_close, open_, close, div)
        nav *= growth
        # The benchmark buys QQQ at the same first open and never trades again.
        hold *= close / open_ if not rows and hold == 1.0 else (close + div) / prev_close
        ledger.append("core_nav", {
            "session": day, "nav": round(nav, 8), "hold_nav": round(hold, 8),
            "weight_close": round(weight, 8), "traded": round(traded, 6),
            "open": open_, "close": close, "dividend": div})


async def close_washouts(ledger: Ledger, qqq, session: date) -> None:
    done = {(r["session"], r["ticker"]) for r in ledger.read("washout_results")}
    due = [s for s in ledger.read("washout_signals")
           if (s["session"], s["ticker"]) not in done and date.fromisoformat(s["exit_on"]) <= session]
    for sig in due:
        start, end = date.fromisoformat(sig["execute_on"]), date.fromisoformat(sig["exit_on"])
        controls = [c for c in sig["controls"].split(";") if c]
        frames = await data.many_bars([sig["ticker"], *controls], start, end)

        def trade(ticker: str) -> tuple[float, float, float] | None:
            f = frames[ticker]
            if start not in f.index:
                return None  # did not open: not filled
            entry, exit_ = float(f.open[start]), float(f.close.iloc[-1])
            return entry, exit_, exit_ / entry - 1 - rules.WASHOUT_COST

        mine = trade(sig["ticker"])
        row = dict.fromkeys(("entry_open", "exit_close", "net", "control_net", "qqq",
                             "vs_controls", "vs_qqq"))
        if mine:
            others = [t[2] for t in map(trade, controls) if t]
            control = float(np.mean(others)) if others else None
            index = float(qqq.close[end] / qqq.open[start] - 1)
            row.update(entry_open=mine[0], exit_close=mine[1], net=round(mine[2], 6),
                       control_net=None if control is None else round(control, 6),
                       qqq=round(index, 6), vs_qqq=round(mine[2] - index, 6),
                       vs_controls=None if control is None else round(mine[2] - control, 6))
            status = "closed" if end in frames[sig["ticker"]].index else "closed_early_last_price"
        else:
            status = "not_filled"
        ledger.append("washout_results", {
            "session": sig["session"], "ticker": sig["ticker"], "status": status, **row})


async def find_washouts(ledger: Ledger, vix: float, session: date) -> tuple[list[dict], str | None]:
    if vix < rules.VIX_MIN:
        return [], None
    try:
        members = await data.nasdaq100()
        frames = await data.many_bars(members, session - timedelta(days=120), session)
    except data.DataError as exc:
        return [], str(exc)  # the core must still run
    sessions = trading_sessions(session - timedelta(days=120), session)
    closes = {t: f.close.reindex(sessions).to_numpy(dtype=float) for t, f in frames.items()}
    fresh = sum(np.isfinite(c[-1]) for c in closes.values())
    if fresh < 0.9 * len(members):
        return [], f"only {fresh} of {len(members)} members have a bar"
    # Free again once the exit session has closed, i.e. a position exiting today counts as flat.
    still_open = {s["ticker"] for s in ledger.read("washout_signals")
                  if date.fromisoformat(s["exit_on"]) > session}
    found = rules.washout(closes, vix, still_open)
    execute_on = next_trading_day(session)
    for s in found:
        ledger.append("washout_signals", {
            "session": session, "execute_on": execute_on,
            "exit_on": add_sessions(session, rules.HOLD_SESSIONS), "ticker": s["ticker"],
            "z": round(s["z"], 4), "sigma": round(s["sigma"], 6), "vix": vix,
            "controls": ";".join(s["controls"]), "rules": rules.RULES_VERSION})
    return found, None


def message(ledger: Ledger, session: date, vix: float, found: list[dict], problem: str | None) -> str:
    d = ledger.read("core_decisions")[-1]
    target, execute_on = float(d["target"]), date.fromisoformat(d["execute_on"])
    lines = [f"MAS PAPER · close of {session:%a %d %b %Y}", ""]
    if d["changed"] == "yes":
        lines.append(f"CORE: change to {target:.0%} QQQ, {1 - target:.0%} cash "
                     f"at the open on {execute_on:%a %d %b}")
    else:
        lines.append(f"CORE: no trade. Target stays {target:.0%} QQQ, {1 - target:.0%} cash")
    lines.append(f"Why: QQQ 20-day volatility {float(d['vol']):.1%}, limit {rules.VOL_TARGET:.0%}")
    nav = ledger.read("core_nav")
    if nav:
        lines.append(f"Paper result since start: {float(nav[-1]['nav']) - 1:+.1%} "
                     f"(QQQ held outright {float(nav[-1]['hold_nav']) - 1:+.1%})")
    lines.append("")
    if problem:
        lines.append(f"WASHOUT: not checked ({problem})")
    elif vix < rules.VIX_MIN:
        lines.append(f"WASHOUT: off. VIX {vix:.1f} is below {rules.VIX_MIN:.0f}")
    elif not found:
        lines.append(f"WASHOUT: on (VIX {vix:.1f}), no new names")
    else:
        lines.append(f"WASHOUT watchlist, VIX {vix:.1f}: "
                     + ", ".join(f"{s['ticker']} ({s['z']:.1f}σ)" for s in found))
    closed = [r for r in ledger.read("washout_results") if r["net"]]
    if closed:
        lines.append(f"Washout record: {len(closed)} closed, average "
                     f"{np.mean([float(r['net']) for r in closed]):+.2%}, "
                     f"vs QQQ {np.mean([float(r['vs_qqq']) for r in closed]):+.2%}")
    return "\n".join(lines)


async def send(text: str) -> None:
    s = get_settings()
    if not (s.telegram_bot_token and s.telegram_chat_id):
        print("(no Telegram settings; message not sent)")
        return
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(f"https://api.telegram.org/bot{s.telegram_bot_token}/sendMessage",
                                 json={"chat_id": s.telegram_chat_id, "text": text})
    if resp.status_code != 200:
        raise data.DataError(f"Telegram: HTTP {resp.status_code}")


async def run(folder: Path, now: datetime) -> str | None:
    """Returns the message, or None when this session is already recorded."""
    if now.astimezone(NY).year > CALENDAR_ENDS:
        raise data.DataError("extend the holiday calendar in src/utils/trading_calendar.py")
    ledger, session = Ledger(folder), last_session(now)
    decisions = ledger.read("core_decisions")
    if any(d["session"] == str(session) for d in decisions):
        return None
    execute_on = next_trading_day(session)
    if now >= datetime.combine(execute_on, time(9, 30), NY):
        raise data.DataError(f"too late to decide for {session}: its next open has passed")

    nav = ledger.read("core_nav")
    unsettled = [date.fromisoformat(s["execute_on"]) for s in ledger.read("washout_signals")]
    first = min([session, *(date.fromisoformat(r["session"]) for r in (nav[-1:] or decisions[:1])),
                 *unsettled[-200:]]) - timedelta(days=60)
    qqq = await data.bars("QQQ", first, session)
    if session not in qqq.index:
        raise data.DataError(f"QQQ bar for {session} is not published yet")
    window = trading_sessions(session - timedelta(days=45), session)[-(rules.VOL_LOOKBACK + 1):]
    vol = rules.realised_vol(qqq.close.reindex(window).to_numpy())
    vix, vix_source = await data.vix_close(session)
    divs = await data.dividends("QQQ", first)

    # Everything the core needs is in hand; from here on rows are written.
    mark_core(ledger, qqq, divs, session)
    current = float(decisions[-1]["target"]) if decisions else None
    target = rules.core_target(vol, current)
    ledger.append("core_decisions", {
        "session": session, "execute_on": execute_on,
        "decided_at_utc": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "rules": rules.RULES_VERSION, "close": qqq.close[session], "vol": round(vol, 6),
        "target": round(target, 6), "changed": "yes" if target != current else "no",
        "vix": vix, "vix_source": vix_source, "code_sha": os.environ.get("GITHUB_SHA", "local")[:12]})
    problem = None
    try:
        await close_washouts(ledger, qqq, session)
    except data.DataError as exc:
        problem = str(exc)  # stays open, retried tomorrow
    found, trouble = await find_washouts(ledger, vix, session)
    return message(ledger, session, vix, found, trouble or problem)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=Path("ledger"))
    parser.add_argument("--no-send", action="store_true", help="print the message only")
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO lines contain API keys
    try:
        text = asyncio.run(run(args.ledger, datetime.now(timezone.utc)))
        if text is None:
            print("Already recorded for this session. Nothing to do.")
            return 0
        print(text)
        if not args.no_send:
            asyncio.run(send(text))
    except data.DataError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
