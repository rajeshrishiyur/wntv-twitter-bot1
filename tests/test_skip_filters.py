"""Tests for Kazonomics skip filters ('dick rules')."""

from __future__ import annotations

import time

import pytest

from src.data.price_store import PriceStore
from src.markets.baseline import BaselineTracker
from src.strategy.signals import SignalType
from src.strategy.skip_filters import (
    SkipFilterConfig,
    SkipState,
    check_entry_skip,
    note_bull_flag,
    should_emit_skip_watch,
    update_skip_state,
)
from src.strategy.system1 import System1Engine


def test_miracle_pct_skips_low_probability_entry():
    state = SkipState()
    config = SkipFilterConfig(miracle_price_threshold=0.15)
    decision = check_entry_skip(state, current=0.12, pattern_type="bull_flag", config=config)
    assert decision.skip is True
    assert "dick rule:" in decision.reason
    assert "miracle" in decision.reason.lower()


def test_miracle_pct_size_down_option():
    state = SkipState()
    config = SkipFilterConfig(
        miracle_price_threshold=0.15,
        miracle_action="size_down",
        miracle_size_multiplier=0.5,
    )
    decision = check_entry_skip(state, current=0.10, pattern_type="momentum", config=config)
    assert decision.skip is False
    assert decision.size_multiplier == 0.5


def test_thin_upside_skips_dominant_favorite():
    """Buying YES at 80¢+ when max_entry_price_pct=0.80 should be blocked."""
    state = SkipState()
    config = SkipFilterConfig(miracle_price_threshold=0.15, max_entry_price_pct=0.80)
    for price in (0.80, 0.85, 0.90, 0.95, 0.99):
        decision = check_entry_skip(state, current=price, pattern_type="momentum", config=config)
        assert decision.skip is True, f"Expected skip at {price}"
        assert "thin upside" in decision.reason


def test_thin_upside_allows_entry_just_below_max():
    """Just below max_entry_price_pct should be allowed — favorites can be traded."""
    state = SkipState()
    config = SkipFilterConfig(miracle_price_threshold=0.15, max_entry_price_pct=0.80)
    decision = check_entry_skip(state, current=0.7999, pattern_type="momentum", config=config)
    assert decision.skip is False


def test_thin_upside_allows_midrange_and_favorite_entry():
    """Midrange (20-79¢) including favorites in the 65-79¢ zone should pass."""
    state = SkipState()
    config = SkipFilterConfig(miracle_price_threshold=0.15, max_entry_price_pct=0.80)
    for price in (0.20, 0.40, 0.60, 0.66, 0.72, 0.75, 0.79):
        decision = check_entry_skip(state, current=price, pattern_type="double_bottom", config=config)
        assert decision.skip is False, f"Should allow entry at {price}"


def test_stuck_at_resistance_skips_breakout_patterns():
    state = SkipState(
        resistance_tests=3,
        resistance_broken=False,
        resistance_level=0.60,
    )
    config = SkipFilterConfig(min_resistance_tests_to_skip=3)
    decision = check_entry_skip(state, current=0.595, pattern_type="channel_breakout", config=config)
    assert decision.skip is True
    assert "stuck at resistance" in decision.reason


def test_resistance_broken_allows_entry():
    state = SkipState(resistance_tests=5, resistance_broken=True)
    config = SkipFilterConfig(min_resistance_tests_to_skip=3)
    decision = check_entry_skip(state, current=0.62, pattern_type="bull_flag", config=config)
    assert decision.skip is False


def test_failed_bull_flag_skip_after_ticks():
    state = SkipState(tick_count=30, bull_flag_first_seen_tick=5, bull_flag_confirmed=False)
    config = SkipFilterConfig(failed_flag_skip_ticks=20)
    decision = check_entry_skip(state, current=0.55, pattern_type="bull_flag", config=config)
    assert decision.skip is True
    assert "failed breakout" in decision.reason


def test_strong_start_window_blocks_unconfirmed_flag():
    state = SkipState(tick_count=10, bull_flag_first_seen_tick=3, bull_flag_confirmed=False)
    config = SkipFilterConfig(strong_start_ticks=20, failed_flag_skip_ticks=100)
    decision = check_entry_skip(state, current=0.58, pattern_type="bull_flag", config=config)
    assert decision.skip is True
    assert "strong start" in decision.reason


def test_update_skip_state_counts_resistance_touches():
    state = SkipState()
    config = SkipFilterConfig(
        resistance_lookback_ticks=10,
        resistance_touch_tolerance_pct=0.01,
        breakout_confirm_pct=0.01,
    )
    # Oscillate near 0.60 resistance without breaking above 0.606
    prices = [0.50, 0.52, 0.55, 0.58, 0.60, 0.59, 0.595, 0.59, 0.595, 0.59]
    for i in range(len(prices)):
        update_skip_state(state, prices[: i + 1], prices[i], config)
    assert state.resistance_tests >= 1
    assert state.resistance_level is not None


def test_should_emit_skip_watch_debounces():
    state = SkipState()
    assert should_emit_skip_watch(state, "dick rule: stuck at resistance") is True
    assert should_emit_skip_watch(state, "dick rule: stuck at resistance") is False
    assert should_emit_skip_watch(state, "dick rule: miracle %") is True


def test_note_bull_flag_tracks_lifecycle():
    state = SkipState()
    note_bull_flag(state, forming=True, confirmed=False)
    assert state.bull_flag_first_seen_tick == 0
    state.tick_count = 5
    note_bull_flag(state, forming=True, confirmed=True)
    assert state.bull_flag_confirmed is True


DB_PARAMS = {
    "lookback_ticks": 60,
    "min_depth_pct": 0.03,
    "max_time_between_bottoms_seconds": 3600,
    "min_bounce_pct": 0.01,
    "breakout_confirm_pct": 0.003,
    "min_ticks_between_bottoms": 2,
}

BF_PARAMS = {
    "min_flagpole_pct": 0.02,
    "max_consolidation_ticks": 20,
    "max_retrace_pct": 0.6,
    "min_consolidation_ticks": 4,
    "breakout_confirm_pct": 0.003,
}


def test_system1_emits_watch_on_miracle_skip():
    engine = System1Engine(
        baseline_tracker=BaselineTracker(),
        pattern_params={"double_bottom": DB_PARAMS, "bull_flag": BF_PARAMS},
        min_price_ticks=10,
        skip_config=SkipFilterConfig(miracle_price_threshold=0.20),
    )
    store = PriceStore()
    ticker = "LOW-PROB"
    baseline = 0.18
    for i, p in enumerate([baseline] * 5 + [baseline + 0.01] * 15):
        store.add(ticker, p, time.time() + i)

    side_state = engine._get_side_state(ticker, "yes")
    side_state.skip_state.resistance_tests = 5
    side_state.skip_state.resistance_broken = False

    signals = engine.evaluate(ticker, "yes", store)
    watch = [s for s in signals if s.signal_type == SignalType.WATCH and "dick rule:" in s.reason]
    assert len(watch) >= 1


def test_system1_skip_reason_logged_once_per_reason():
    engine = System1Engine(
        baseline_tracker=BaselineTracker(),
        pattern_params={
            "double_bottom": DB_PARAMS,
            "bull_flag": BF_PARAMS,
            "momentum": {"lookback_ticks": 10, "min_slope_pct": 0.0001, "min_ticks": 10},
        },
        min_price_ticks=10,
        skip_config=SkipFilterConfig(
            miracle_price_threshold=0.20,
            min_resistance_tests_to_skip=2,
        ),
    )
    store = PriceStore()
    ticker = "DEBOUNCE"
    baseline = 0.16
    # Stay below miracle threshold while rising (momentum pattern)
    for i, p in enumerate([baseline] * 5 + [baseline + 0.005 * j for j in range(1, 8)]):
        store.add(ticker, p, time.time() + i)

    side_state = engine._get_side_state(ticker, "yes")
    side_state.skip_state.resistance_tests = 5
    side_state.skip_state.resistance_broken = False

    first = engine.evaluate(ticker, "yes", store)
    second = engine.evaluate(ticker, "yes", store)
    watch_first = [s for s in first if s.signal_type == SignalType.WATCH and "dick rule:" in s.reason]
    watch_second = [s for s in second if s.signal_type == SignalType.WATCH and "dick rule:" in s.reason]
    assert len(watch_first) >= 1
    assert len(watch_second) == 0
