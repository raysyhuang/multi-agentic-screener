"""Market data for the daily job. Anything missing or stale raises; nothing is guessed."""

from __future__ import annotations

import asyncio
import csv
import io
from datetime import date, timedelta

import httpx
import pandas as pd

from src.config import get_settings
from src.data.polygon_client import BASE_URL as POLYGON_URL
from src.data.polygon_client import PolygonClient

CBOE_VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
FMP = "https://financialmodelingprep.com/stable"


class DataError(RuntimeError):
    """Safe to print: messages never contain a URL or a key."""


async def _get(url: str, params: dict | None = None) -> httpx.Response:
    label = url.split("//")[1].split("/")[0]
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(url, params=params)
            if resp.status_code == 200:
                return resp
            problem = f"HTTP {resp.status_code}"
            if resp.status_code in (401, 402, 403, 404):
                break
        except httpx.HTTPError as exc:
            problem = type(exc).__name__
        await asyncio.sleep(2 ** attempt)
    raise DataError(f"{label}: {problem}")


async def bars(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Split-adjusted daily bars indexed by date, with `open` and `close`."""
    try:
        df = await PolygonClient().get_ohlcv(ticker, start, end)
    except Exception as exc:
        raise DataError(f"{ticker} bars: {type(exc).__name__}") from None
    if df.empty:
        return pd.DataFrame(columns=["open", "close"])
    return df.drop_duplicates("date", keep="last").set_index("date")[["open", "close"]].astype(float)


async def many_bars(tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    gate = asyncio.Semaphore(8)

    async def one(ticker: str) -> pd.DataFrame:
        async with gate:
            return await bars(ticker, start, end)

    frames = await asyncio.gather(*(one(t) for t in tickers))
    return dict(zip(tickers, frames, strict=True))


async def dividends(ticker: str, start: date) -> dict[date, float]:
    resp = await _get(f"{POLYGON_URL}/v3/reference/dividends", {
        "ticker": ticker, "ex_dividend_date.gte": str(start), "limit": 100,
        "apiKey": get_settings().polygon_api_key})
    out: dict[date, float] = {}
    for row in resp.json().get("results", []):
        day = date.fromisoformat(row["ex_dividend_date"])
        out[day] = out.get(day, 0.0) + float(row["cash_amount"])
    return out


def parse_cboe(text: str, session: date) -> float | None:
    for row in csv.DictReader(io.StringIO(text)):
        month, day, year = row["DATE"].split("/")
        if date(int(year), int(month), int(day)) == session:
            return float(row["CLOSE"])
    return None


async def vix_close(session: date) -> tuple[float, str]:
    """Official Cboe close for exactly this session, else FMP's, else an error."""
    try:
        value = parse_cboe((await _get(CBOE_VIX)).text, session)
        if value:
            return value, "cboe"
    except (DataError, KeyError, ValueError):
        pass
    resp = await _get(f"{FMP}/historical-price-eod/light", {
        "symbol": "^VIX", "from": str(session - timedelta(days=5)), "to": str(session),
        "apikey": get_settings().fmp_api_key})
    for row in resp.json():
        if row.get("date", "")[:10] == str(session):
            return float(row.get("price") or row["close"]), "fmp"
    raise DataError(f"no VIX close for {session}")


async def nasdaq100() -> list[str]:
    resp = await _get(f"{FMP}/nasdaq-constituent", {"apikey": get_settings().fmp_api_key})
    rows = resp.json()
    names = sorted({r["symbol"] for r in rows if r.get("symbol")}) if isinstance(rows, list) else []
    if not 95 <= len(names) <= 110:
        raise DataError(f"Nasdaq-100 list has {len(names)} names")
    return names
