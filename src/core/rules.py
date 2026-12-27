"""The two rules. Pure functions, no I/O. Every strategy number in the repo is in this file.

CORE     Hold QQQ, sized so its recent volatility is at most 15% a year. Never more than 100%.
WASHOUT  When VIX closes at 25 or more, list Nasdaq-100 stocks that fell 2.5 sigma in 5 sessions.
         Paper observation only. It is not the MAS-Panic v1.3 cohort.

Evidence and limits: docs/REDESIGN_2026-12-27.md. Changing a number here is a new strategy:
bump RULES_VERSION and register it in docs/research_registry.md first.
"""

from __future__ import annotations

import math

import numpy as np

RULES_VERSION = "core-1.0/washout-1.0"

VOL_TARGET = 0.15      # yearly volatility the core aims not to exceed
VOL_LOOKBACK = 20      # sessions
BAND = 0.10            # ignore changes in target smaller than 10 points
CORE_COST = 0.0005     # 5 bp of traded value

VIX_MIN = 25.0
Z_MAX = -2.5
DROP_SESSIONS = 5
SIGMA_WINDOW, SIGMA_MIN = 60, 55
HOLD_SESSIONS = 10
WASHOUT_COST = 0.0020  # round trip
MAX_CONTROLS, CALIPER = 5, 0.25


def realised_vol(closes: np.ndarray) -> float:
    """Yearly volatility from the last VOL_LOOKBACK daily log returns."""
    closes = np.asarray(closes, dtype=float)[-(VOL_LOOKBACK + 1):]
    if len(closes) < VOL_LOOKBACK + 1 or not np.all(np.isfinite(closes)) or np.any(closes <= 0):
        raise ValueError(f"need {VOL_LOOKBACK + 1} valid closes")
    vol = float(np.std(np.diff(np.log(closes)), ddof=1) * math.sqrt(252))
    if vol <= 0:
        raise ValueError("volatility is zero: stale prices")
    return vol


def core_target(vol: float, current: float | None) -> float:
    """Share of the account in QQQ. `current` is the target now in force, None on day one."""
    wanted = min(1.0, VOL_TARGET / vol)
    if current is None or abs(wanted - current) > BAND:
        return wanted
    return current


def core_day(weight: float, new_target: float | None, prev_close: float, open_: float,
             close: float, dividend: float = 0.0) -> tuple[float, float, float]:
    """One session of the paper account: (growth factor, closing weight, share traded).

    `new_target` is set only when yesterday's decision changed it; the trade is at today's open.
    """
    overnight = (open_ + dividend) / prev_close - 1
    growth = 1 + weight * overnight
    held = weight * (1 + overnight) / growth
    after = held if new_target is None else new_target
    traded = abs(after - held)
    growth *= 1 - CORE_COST * traded
    day = close / open_ - 1
    growth *= 1 + after * day
    return growth, after * (1 + day) / (1 + after * day), traded


def sigma(closes: np.ndarray) -> float:
    """Daily volatility over the last 60 returns; NaN if fewer than 55 are valid.

    A missing close invalidates both returns that touch it. Nothing is bridged.
    """
    closes = np.asarray(closes, dtype=float)[-(SIGMA_WINDOW + 1):]
    returns = np.diff(np.log(closes))
    returns = returns[np.isfinite(returns)]
    return float(np.std(returns, ddof=1)) if len(returns) >= SIGMA_MIN else math.nan


def washout(closes: dict[str, np.ndarray], vix: float, already_open: set[str]) -> list[dict]:
    """New washout names, worst first, each with its volatility-matched controls.

    `closes` holds each member's closes aligned to the same sessions (NaN where missing).
    """
    if vix < VIX_MIN:
        return []
    z, vol = {}, {}
    for ticker, series in closes.items():
        series = np.asarray(series, dtype=float)
        if len(series) <= DROP_SESSIONS:
            continue
        before, now = sigma(series[:-DROP_SESSIONS]), sigma(series)
        drop = series[-1] / series[-1 - DROP_SESSIONS] - 1
        if all(math.isfinite(x) for x in (before, now, drop)) and before > 0 and now > 0:
            z[ticker], vol[ticker] = drop / (before * math.sqrt(DROP_SESSIONS)), now
    calm = [t for t in z if z[t] > Z_MAX]
    out = []
    for ticker in sorted((t for t in z if z[t] <= Z_MAX), key=lambda t: (z[t], t)):
        if ticker in already_open:
            continue
        near = sorted((abs(math.log(vol[c] / vol[ticker])), c) for c in calm)
        controls = [c for gap, c in near if gap <= CALIPER][:MAX_CONTROLS]
        out.append({"ticker": ticker, "z": z[ticker], "sigma": vol[ticker], "controls": controls})
    return out
