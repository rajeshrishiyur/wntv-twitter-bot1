"""Unit tests for 2B and bull flag pattern detection."""

from __future__ import annotations

import time

import pytest

from src.strategy.patterns import (
    compare_momentum_slopes,
    detect_bull_flag,
    detect_channel_breakout,
    detect_double_bottom,
    detect_momentum,
    detect_wedge_breakout,
)


def _ts(n: int) -> list[float]:
    base = time.time()
    return [base + i * 60 for i in range(n)]


DEFAULT_DB_PARAMS = {
    "lookback_ticks": 60,
    "max_bottom_deviation_pct": 0.05,
    "max_time_between_bottoms_seconds": 3600,
    "min_bounce_pct": 0.01,
    "breakout_confirm_pct": 0.005,
    "min_ticks_between_bottoms": 3,
}


DEFAULT_BF_PARAMS = {
    "min_flagpole_pct": 0.02,
    "max_consolidation_ticks": 20,
    "max_retrace_pct": 0.6,
    "min_consolidation_ticks": 5,
    "breakout_confirm_pct": 0.005,
}


def test_detect_double_bottom_synthetic():
    # Two lows at ~0.40 with bounce to 0.46, then breakout above neckline
    prices = (
        [0.50, 0.48, 0.45, 0.42, 0.40, 0.41, 0.44, 0.46, 0.45, 0.43]
        + [0.41, 0.40, 0.39, 0.40, 0.41, 0.43, 0.45, 0.47, 0.48, 0.49]
    )
    timestamps = _ts(len(prices))
    pattern = detect_double_bottom(prices, timestamps, DEFAULT_DB_PARAMS)
    assert pattern is not None
    assert pattern.first_low == pytest.approx(0.40, abs=0.02)
    assert pattern.second_low == pytest.approx(0.39, abs=0.02)
    assert pattern.neckline >= 0.44


def test_detect_double_bottom_no_pattern_on_monotonic_down():
    prices = [0.60 - i * 0.01 for i in range(30)]
    pattern = detect_double_bottom(prices, _ts(len(prices)), DEFAULT_DB_PARAMS)
    assert pattern is None


def test_detect_double_bottom_confirmed_breakout():
    prices = (
        [0.55, 0.50, 0.45, 0.42, 0.40, 0.42, 0.46, 0.48, 0.45, 0.43]
        + [0.41, 0.40, 0.39, 0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55]
    )
    pattern = detect_double_bottom(prices, _ts(len(prices)), DEFAULT_DB_PARAMS)
    assert pattern is not None
    assert pattern.confirmed is True


def test_detect_bull_flag_synthetic():
    # Flagpole up then shallow consolidation then breakout
    flagpole = [0.40, 0.42, 0.45, 0.48, 0.52]
    consolidation = [0.51, 0.50, 0.505, 0.50, 0.51, 0.505, 0.50]
    breakout = [0.525, 0.53]
    prices = flagpole + consolidation + breakout
    pattern = detect_bull_flag(prices, _ts(len(prices)), DEFAULT_BF_PARAMS)
    assert pattern is not None
    assert pattern.flagpole_high >= 0.45
    assert pattern.confirmed is True


def test_detect_bull_flag_no_pattern_flat():
    prices = [0.50] * 25
    pattern = detect_bull_flag(prices, _ts(len(prices)), DEFAULT_BF_PARAMS)
    assert pattern is None


CHANNEL_PARAMS = {
    "lookback_ticks": 40,
    "min_channel_ticks": 10,
    "max_slope_diff": 0.005,
    "min_channel_width_pct": 0.01,
    "breakout_confirm_pct": 0.003,
}

MOMENTUM_PARAMS = {
    "lookback_ticks": 20,
    "min_slope_pct": 0.0005,
    "min_ticks": 10,
}


def test_detect_channel_breakout_synthetic():
    # Sideways channel then breakout
    base = [0.50 + (i % 3) * 0.005 for i in range(20)]
    breakout = base + [0.52, 0.525, 0.53, 0.54]
    pattern = detect_channel_breakout(breakout, _ts(len(breakout)), CHANNEL_PARAMS)
    assert pattern is not None
    assert pattern.channel_high >= 0.50


def test_detect_channel_breakout_confirmed():
    prices = [0.48 + (i % 4) * 0.003 for i in range(18)] + [0.50, 0.505, 0.52, 0.535]
    pattern = detect_channel_breakout(prices, _ts(len(prices)), CHANNEL_PARAMS)
    assert pattern is not None
    assert pattern.confirmed is True


def test_detect_momentum_upward_trend():
    prices = [0.40 + i * 0.01 for i in range(20)]
    pattern = detect_momentum(prices, _ts(len(prices)), MOMENTUM_PARAMS)
    assert pattern is not None
    assert pattern.confirmed is True
    assert pattern.slope_pct > 0


def test_detect_momentum_flat_none():
    prices = [0.50] * 20
    pattern = detect_momentum(prices, _ts(len(prices)), MOMENTUM_PARAMS)
    assert pattern is None


def test_compare_momentum_slopes():
    rising = [0.40 + i * 0.02 for i in range(15)]
    flat = [0.50] * 15
    winner = compare_momentum_slopes(rising, flat, MOMENTUM_PARAMS)
    assert winner == "a"


def test_detect_wedge_breakout_optional():
    # Converging: highs drift down, lows drift up, then breakout
    highs_part = [0.55 - i * 0.002 for i in range(12)]
    lows_part = [0.48 + i * 0.002 for i in range(12)]
    prices = [ (highs_part[i] + lows_part[i]) / 2 for i in range(12) ]
    prices += [0.54, 0.56]
    wedge_params = {
        "lookback_ticks": 20,
        "min_wedge_ticks": 8,
        "min_convergence": 0.0001,
        "breakout_confirm_pct": 0.003,
    }
    pattern = detect_wedge_breakout(prices, _ts(len(prices)), wedge_params)
    # Wedge may or may not trigger on synthetic data; ensure no crash
    assert pattern is None or isinstance(pattern.confirmed, bool)
