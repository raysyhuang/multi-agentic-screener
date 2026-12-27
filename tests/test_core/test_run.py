"""End to end on synthetic data: no network, real ledgers in a temp folder."""

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.core import data, run
from src.core.ledger import Ledger
from src.utils.trading_calendar import trading_sessions

DAYS = trading_sessions(date(2025, 9, 1), date(2026, 6, 30))


def series(daily: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, daily, len(DAYS))))
    return pd.DataFrame({"open": close * 1.001, "close": close}, index=DAYS)


class World:
    def __init__(self, monkeypatch):
        self.vix = 15.0
        self.members_fail = False
        self.frames = {"QQQ": series(0.012, 1)}
        self.frames |= {f"N{i:03d}": series(0.015, i + 2) for i in range(100)}

        async def bars(ticker, start, end):
            f = self.frames[ticker]
            return f[(f.index >= start) & (f.index <= end)]

        async def vix_close(session):
            return self.vix, "test"

        async def dividends(ticker, start):
            return {}

        async def nasdaq100():
            if self.members_fail:
                raise data.DataError("financialmodelingprep.com: HTTP 402")
            return [t for t in self.frames if t != "QQQ"]

        for fn in (bars, vix_close, dividends, nasdaq100):
            monkeypatch.setattr(data, fn.__name__, fn)

    def crash(self, ticker: str, day: date, size: float) -> None:
        f = self.frames[ticker]
        f.loc[f.index >= day, ["open", "close"]] *= 1 - size


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def after_close(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 22, 45, tzinfo=timezone.utc)


async def play(folder, days):
    return [await run.run(folder, after_close(d)) for d in days]


async def test_first_run_decides_and_second_run_does_nothing(world, tmp_path):
    day = date(2026, 3, 2)
    text = await run.run(tmp_path, after_close(day))
    assert "CORE: change to" in text and "WASHOUT: off" in text
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert await run.run(tmp_path, after_close(day)) is None
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


async def test_account_starts_at_the_next_open_not_the_signal_close(world, tmp_path):
    await play(tmp_path, [date(2026, 3, 2)])
    assert Ledger(tmp_path).read("core_nav") == []
    await play(tmp_path, [date(2026, 3, 3)])
    nav = Ledger(tmp_path).read("core_nav")
    assert [r["session"] for r in nav] == ["2026-03-03"]
    q = world.frames["QQQ"].loc[date(2026, 3, 3)]
    assert float(nav[0]["hold_nav"]) == pytest.approx(q.close / q.open, abs=1e-6)


async def test_a_missed_run_is_marked_later_but_never_decided_later(world, tmp_path):
    await play(tmp_path, [date(2026, 3, 2), date(2026, 3, 5)])
    book = Ledger(tmp_path)
    assert [r["session"] for r in book.read("core_nav")] == ["2026-03-03", "2026-03-04", "2026-03-05"]
    assert [r["session"] for r in book.read("core_decisions")] == ["2026-03-02", "2026-03-05"]


async def test_late_and_unpublished_sessions_fail(world, tmp_path):
    world.frames["QQQ"] = world.frames["QQQ"].drop(date(2026, 3, 2))
    with pytest.raises(data.DataError, match="not published"):
        await run.run(tmp_path, after_close(date(2026, 3, 2)))
    with pytest.raises(data.DataError, match="too late"):
        await run.run(tmp_path, datetime(2026, 3, 3, 15, 0, tzinfo=timezone.utc))
    assert list(tmp_path.iterdir()) == []


async def test_washout_full_cycle(world, tmp_path):
    day = date(2026, 3, 10)
    world.vix = 31.0
    world.crash("N007", day, 0.35)
    text = await run.run(tmp_path, after_close(day))
    assert "N007" in text
    book = Ledger(tmp_path)
    sig = next(s for s in book.read("washout_signals") if s["ticker"] == "N007")
    assert sig["execute_on"] == "2026-03-11" and sig["exit_on"] == "2026-03-24"
    assert "N007" not in sig["controls"].split(";")

    world.vix = 15.0
    await play(tmp_path, trading_sessions(date(2026, 3, 11), date(2026, 3, 23)))
    assert not [r for r in book.read("washout_results") if r["ticker"] == "N007"]
    await play(tmp_path, [date(2026, 3, 24)])
    done = next(r for r in book.read("washout_results") if r["ticker"] == "N007")
    f = world.frames["N007"]
    expected = f.close[date(2026, 3, 24)] / f.open[date(2026, 3, 11)] - 1 - 0.002
    assert float(done["net"]) == pytest.approx(expected, abs=1e-5)
    assert done["status"] == "closed"


async def test_member_list_failure_does_not_stop_the_core(world, tmp_path):
    world.vix, world.members_fail = 30.0, True
    text = await run.run(tmp_path, after_close(date(2026, 3, 2)))
    assert "WASHOUT: not checked" in text and "CORE:" in text


def test_sessions_and_holidays():
    # Christmas Day: the last session is the 24th. Before the close: the day before.
    assert run.last_session(after_close(date(2026, 12, 25))) == date(2026, 12, 24)
    assert run.last_session(datetime(2026, 3, 3, 15, 0, tzinfo=timezone.utc)) == date(2026, 3, 2)


def test_ledger_refuses_rewrites(tmp_path):
    book = Ledger(tmp_path)
    row = dict.fromkeys(("session", "nav", "hold_nav", "weight_close", "traded", "open", "close",
                         "dividend"), 1)
    book.append("core_nav", row)
    with pytest.raises(ValueError, match="already recorded"):
        book.append("core_nav", row)
    with pytest.raises(ValueError, match="wrong fields"):
        book.append("core_nav", {"session": 2})


def test_cboe_file_must_contain_the_exact_session():
    text = "DATE,OPEN,HIGH,LOW,CLOSE\n12/23/2026,17,18,15,15.68\n"
    assert data.parse_cboe(text, date(2026, 12, 23)) == 15.68
    assert data.parse_cboe(text, date(2026, 12, 24)) is None


async def test_errors_never_carry_the_key(monkeypatch):
    import httpx

    async def boom(self, url, params=None):
        raise httpx.ConnectError(f"failed {url}?apikey=SECRET")

    async def nosleep(_):
        return None

    monkeypatch.setattr(httpx.AsyncClient, "get", boom)
    monkeypatch.setattr(data.asyncio, "sleep", nosleep)
    with pytest.raises(data.DataError) as err:
        await data.nasdaq100()
    assert "SECRET" not in str(err.value)
