"""Unit tests for System2TotalsEngine — entry, exit, and reject_entry rollback."""

from __future__ import annotations

import pytest

from src.data.nba_live import NBAGameState, GAME_STATUS_HALFTIME, GAME_STATUS_LIVE
from src.markets.scanner import QualifiedMarket
from src.strategy.signals import SignalType
from src.strategy.system2_totals import System2TotalsEngine, TotalsState


def _market(strike: float, *, yes_bid: float = 0.30, yes_ask: float = 0.32) -> QualifiedMarket:
    return QualifiedMarket(
        ticker=f"KXNBATOTAL-26MAY25NYKCLE-{int(strike)}",
        title=f"Total in [{int(strike)}, {int(strike) + 3}) — Knicks vs Cavaliers",
        event_ticker="KXNBATOTAL-26MAY25NYKCLE",
        series_ticker="KXNBATOTAL",
        sport="nba",
        volume_dollars=1_500_000,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        last_price=(yes_bid + yes_ask) / 2,
        status="active",
        raw={},
        market_type="totals",
        totals_strike=strike,
    )


def _halftime_state(home: int, away: int) -> NBAGameState:
    return NBAGameState(
        game_id="0042400301",
        home_tricode="CLE",
        away_tricode="NYK",
        home_score=home,
        away_score=away,
        period=2,
        clock_seconds_remaining=0.0,
        seconds_elapsed_total=1440.0,
        seconds_remaining_total=1440.0,
        status=GAME_STATUS_HALFTIME,
        source="cdn.nba.com",
    )


def _q3_state(home: int, away: int, *, secs_left_in_q3: float = 320.0) -> NBAGameState:
    elapsed = 1440.0 + (720.0 - secs_left_in_q3)
    remaining = 720.0 + secs_left_in_q3  # rest of Q3 + full Q4
    return NBAGameState(
        game_id="0042400301",
        home_tricode="CLE",
        away_tricode="NYK",
        home_score=home,
        away_score=away,
        period=3,
        clock_seconds_remaining=secs_left_in_q3,
        seconds_elapsed_total=elapsed,
        seconds_remaining_total=remaining,
        status=GAME_STATUS_LIVE,
        source="cdn.nba.com",
    )


# ---------------------------------------------------------------------------
# Entry logic


def test_entry_yes_when_fair_p_exceeds_yes_ask_by_min_edge():
    """Halftime, total 105, pace 4.375 -> E[total] ~214.2.

    For bucket 213-216 (centered on E[total]) the model gives ~30% probability.
    A market priced at yes_ask = 0.10 gives a +20¢ edge, easily clearing 4¢.
    """
    eng = System2TotalsEngine(min_edge=0.04, sigma_per_min=1.6,
                              enable_after_halftime_only=True)
    market = _market(213, yes_bid=0.08, yes_ask=0.10)
    gs = _halftime_state(home=55, away=50)
    ladder = [210, 213, 216, 219, 222]
    sigs = eng.evaluate(market, gs, ladder)
    assert len(sigs) == 1
    assert sigs[0].signal_type == SignalType.ENTER_LONG
    assert sigs[0].side == "yes"
    # Position state should be marked yes
    assert eng._get_position_state(market.ticker).state == TotalsState.IN_POSITION_YES


def test_entry_no_when_market_overpriced_relative_to_fair():
    """Bucket 222-225 sits in the right tail (fair_p ~7%). If market quotes
    yes at 0.30 (NO at 0.70), buying NO has +23¢ edge: (1-0.07) - 0.70 = 0.23."""
    eng = System2TotalsEngine(min_edge=0.04, sigma_per_min=1.6)
    market = _market(222, yes_bid=0.30, yes_ask=0.32)
    gs = _halftime_state(home=55, away=50)
    ladder = [210, 213, 216, 219, 222, 225]
    sigs = eng.evaluate(market, gs, ladder)
    assert len(sigs) == 1
    assert sigs[0].signal_type == SignalType.ENTER_LONG
    assert sigs[0].side == "no"
    assert eng._get_position_state(market.ticker).state == TotalsState.IN_POSITION_NO


def test_no_entry_when_edge_below_threshold():
    """If both YES and NO are priced near fair, no signal.

    fair_p for [213, 216) at halftime with 105 total + 4.375 pace ~= 0.152.
    YES quote 0.13/0.16 has edge_yes = -0.008 (below threshold) and
    edge_no = (1-0.152) - (1-0.13) = -0.022 (also below) so no signal fires.
    """
    eng = System2TotalsEngine(min_edge=0.04, sigma_per_min=1.6)
    market = _market(213, yes_bid=0.13, yes_ask=0.16)
    gs = _halftime_state(home=55, away=50)
    ladder = [210, 213, 216, 219, 222]
    sigs = eng.evaluate(market, gs, ladder)
    assert sigs == []


def test_no_entry_before_min_minutes_elapsed():
    eng = System2TotalsEngine(
        min_edge=0.04, sigma_per_min=1.6,
        enable_after_halftime_only=False,
        min_minutes_elapsed=6.0,
    )
    market = _market(213, yes_bid=0.05, yes_ask=0.08)
    # Q1, only 4 min in
    gs = NBAGameState(
        game_id="g", home_tricode="CLE", away_tricode="NYK",
        home_score=10, away_score=12, period=1,
        clock_seconds_remaining=480.0,
        seconds_elapsed_total=240.0,
        seconds_remaining_total=2640.0,
        status=GAME_STATUS_LIVE, source="cdn.nba.com",
    )
    sigs = eng.evaluate(market, gs, [210, 213, 216])
    assert sigs == []


def test_no_entry_when_halftime_only_and_in_q1():
    eng = System2TotalsEngine(
        min_edge=0.04, sigma_per_min=1.6, enable_after_halftime_only=True,
    )
    market = _market(213, yes_bid=0.05, yes_ask=0.08)
    gs = NBAGameState(
        game_id="g", home_tricode="CLE", away_tricode="NYK",
        home_score=20, away_score=18, period=2,
        clock_seconds_remaining=120.0,
        seconds_elapsed_total=1320.0,  # 0:30 left in Q2 -> not yet halftime
        seconds_remaining_total=1560.0,
        status=GAME_STATUS_LIVE, source="cdn.nba.com",
    )
    sigs = eng.evaluate(market, gs, [210, 213, 216])
    assert sigs == []


def test_max_entry_price_caps_yes():
    """Even with positive edge, don't enter at >85¢ on YES."""
    eng = System2TotalsEngine(
        min_edge=0.01, sigma_per_min=1.6, max_yes_entry_price=0.85,
    )
    # Tail bucket -> fair_p high; market at 0.92 has small edge but exceeds cap.
    market = _market(210, yes_bid=0.91, yes_ask=0.92)
    gs = _halftime_state(home=55, away=50)
    sigs = eng.evaluate(market, gs, [210, 213, 216, 219, 222])
    # Should not emit a YES entry (too expensive); may or may not emit NO.
    yes_entries = [s for s in sigs if s.signal_type == SignalType.ENTER_LONG and s.side == "yes"]
    assert yes_entries == []


# ---------------------------------------------------------------------------
# Exit logic


def test_edge_collapse_exits_yes_position():
    eng = System2TotalsEngine(min_edge=0.04, sigma_per_min=1.6,
                              edge_collapse_exit_threshold=0.01)
    market = _market(213, yes_bid=0.08, yes_ask=0.10)
    gs = _halftime_state(home=55, away=50)
    ladder = [210, 213, 216, 219, 222]
    eng.evaluate(market, gs, ladder)  # opens YES
    assert eng._get_position_state(market.ticker).state == TotalsState.IN_POSITION_YES

    # Now bid/ask creep up so edge ~ 0 (yes_ask near fair_p)
    market.yes_bid = 0.30
    market.yes_ask = 0.31
    sigs = eng.evaluate(market, gs, ladder)
    assert any(s.signal_type == SignalType.EXIT for s in sigs)
    assert eng._get_position_state(market.ticker).state == TotalsState.FLAT


def test_hard_time_exit_inside_60_seconds():
    eng = System2TotalsEngine(min_edge=0.04, sigma_per_min=1.6,
                              hard_time_exit_seconds=60.0)
    market = _market(213, yes_bid=0.08, yes_ask=0.10)
    gs_open = _halftime_state(home=55, away=50)
    eng.evaluate(market, gs_open, [210, 213, 216, 219, 222])
    assert eng._get_position_state(market.ticker).state == TotalsState.IN_POSITION_YES

    # Q4 with 30 seconds left
    gs_late = NBAGameState(
        game_id="g", home_tricode="CLE", away_tricode="NYK",
        home_score=110, away_score=108, period=4,
        clock_seconds_remaining=30.0,
        seconds_elapsed_total=2850.0,
        seconds_remaining_total=30.0,
        status=GAME_STATUS_LIVE, source="cdn.nba.com",
    )
    sigs = eng.evaluate(market, gs_late, [210, 213, 216, 219, 222])
    assert sigs and sigs[0].signal_type == SignalType.EXIT
    assert "hard_time_exit" in sigs[0].reason


# ---------------------------------------------------------------------------
# reject_entry rollback


def test_reject_entry_resets_state():
    eng = System2TotalsEngine(min_edge=0.04, sigma_per_min=1.6)
    market = _market(213, yes_bid=0.08, yes_ask=0.10)
    gs = _halftime_state(home=55, away=50)
    eng.evaluate(market, gs, [210, 213, 216, 219, 222])
    assert eng._get_position_state(market.ticker).state == TotalsState.IN_POSITION_YES

    eng.reject_entry(market.ticker, "yes")
    assert eng._get_position_state(market.ticker).state == TotalsState.FLAT
    assert eng._get_position_state(market.ticker).entry_price is None


def test_reject_entry_noop_when_already_flat():
    eng = System2TotalsEngine()
    eng.reject_entry("KXNBATOTAL-1-216", "yes")  # never entered — should not raise


# ---------------------------------------------------------------------------
# from_config


def test_from_config_loads_pace_adj_and_thresholds():
    cfg = {
        "min_edge": 0.05,
        "sigma_per_min": 2.0,
        "enable_after_halftime_only": False,
        "max_position_yes_price": 0.80,
        "pace_adj": {
            "garbage_time_factor": 0.6,
            "clutch_factor": 1.4,
            "second_half_lift": 1.05,
        },
    }
    eng = System2TotalsEngine.from_config(cfg)
    assert eng.min_edge == 0.05
    assert eng.sigma_per_min == 2.0
    assert eng.enable_after_halftime_only is False
    assert eng.max_yes_entry_price == 0.80
    assert eng.pace_adj_cfg.garbage_time_factor == 0.6
    assert eng.pace_adj_cfg.clutch_factor == 1.4
    assert eng.pace_adj_cfg.second_half_lift == 1.05


def test_evaluate_skips_when_market_lacks_strike():
    eng = System2TotalsEngine()
    market = _market(213)
    market.totals_strike = None
    sigs = eng.evaluate(market, _halftime_state(55, 50), [])
    assert sigs == []
