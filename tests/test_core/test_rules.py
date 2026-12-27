import math

import numpy as np
import pytest

from src.core import rules


def path(daily: float, n: int = 80) -> np.ndarray:
    """Alternating +/- moves with a known size."""
    return 100 * np.exp(np.cumsum([daily if i % 2 else -daily for i in range(n)]))


def test_volatility_matches_hand_calculation():
    closes = path(0.01, 21)
    r = np.diff(np.log(closes))
    assert rules.realised_vol(closes) == pytest.approx(r.std(ddof=1) * math.sqrt(252))


def test_volatility_refuses_short_missing_or_frozen_prices():
    with pytest.raises(ValueError):
        rules.realised_vol(path(0.01, 20))
    bad = path(0.01, 21)
    bad[5] = np.nan
    with pytest.raises(ValueError):
        rules.realised_vol(bad)
    with pytest.raises(ValueError):
        rules.realised_vol(np.full(21, 100.0))


@pytest.mark.parametrize("vol, current, expected", [
    (0.10, None, 1.0),      # calm: fully invested, never levered
    (0.30, None, 0.5),
    (0.30, 0.55, 0.55),     # inside the 10-point band: do nothing
    (0.30, 0.61, 0.5),      # outside it: move all the way
    (0.75, 1.0, 0.2),
])
def test_core_target(vol, current, expected):
    assert rules.core_target(vol, current) == pytest.approx(expected)


def test_day_without_trade_just_drifts():
    growth, weight, traded = rules.core_day(0.5, None, 100, 101, 102)
    assert growth == pytest.approx(1 + 0.5 * 0.02)
    assert traded == 0
    assert weight == pytest.approx(0.51 / 1.01)


def test_change_trades_at_the_open_so_the_gap_belongs_to_the_old_weight():
    growth, _, traded = rules.core_day(1.0, 0.0, 100, 90, 45)
    assert traded == pytest.approx(1.0)
    assert growth == pytest.approx(0.9 * (1 - rules.CORE_COST))  # missed the fall after the open


def test_dividend_is_earned_overnight():
    growth, _, _ = rules.core_day(1.0, None, 100, 99, 99, dividend=1.0)
    assert growth == pytest.approx(1.0)


def market(drop: float = 0.20) -> dict[str, np.ndarray]:
    names = {t: path(s) for t, s in (("AAA", .010), ("BBB", .011), ("CCC", .012), ("WILD", .05))}
    fallen = path(0.0105)
    fallen[-1] = fallen[-6] * (1 - drop)
    return {**names, "FELL": fallen}


def test_washout_needs_stress():
    assert rules.washout(market(), vix=24.99, already_open=set()) == []
    assert [s["ticker"] for s in rules.washout(market(), 25.0, set())] == ["FELL"]


def test_washout_ignores_small_drops_and_open_positions():
    assert rules.washout(market(drop=0.01), 30, set()) == []
    assert rules.washout(market(), 30, {"FELL"}) == []


def test_controls_are_volatility_matched_and_never_washouts():
    signal = rules.washout(market(), 30, set())[0]
    assert "FELL" not in signal["controls"] and "WILD" not in signal["controls"]
    for name in signal["controls"]:
        assert abs(math.log(rules.sigma(market()[name]) / signal["sigma"])) <= rules.CALIPER


def test_missing_close_invalidates_both_returns_that_touch_it():
    closes = path(0.01, 61)
    closes[10:13] = np.nan          # four returns lost: 56 left
    assert math.isfinite(rules.sigma(closes))
    closes[20] = np.nan             # two more: 54 left
    assert math.isnan(rules.sigma(closes))
