"""Tests for paper broker learning outcome recording."""

from __future__ import annotations

import pytest

from src.data.trading_store import TradingStore
from src.strategy.signals import Signal, SignalType
from src.trading.paper import PaperBroker


@pytest.fixture
def store(tmp_path):
    s = TradingStore(str(tmp_path / "paper.db"), initial_bankroll=1000.0)
    yield s
    s.close()


def test_paper_broker_records_outcome_on_exit(store):
    broker = PaperBroker(default_count=1, store=store, mode="paper")
    broker.update_quotes("KXNBAGAME-TEST", yes_bid=0.54, yes_ask=0.56)

    entry = Signal(
        signal_type=SignalType.ENTER_LONG,
        ticker="KXNBAGAME-TEST",
        side="yes",
        price=0.55,
        reason="Channel breakout",
        pattern_type="channel_breakout",
    )
    broker.handle_signal(entry)

    broker.update_quotes("KXNBAGAME-TEST", yes_bid=0.62, yes_ask=0.64)
    exit_sig = Signal(
        signal_type=SignalType.EXIT,
        ticker="KXNBAGAME-TEST",
        side="yes",
        price=0.63,
        reason="Std-dev exit",
        pattern_type="channel_breakout",
    )
    broker.handle_signal(exit_sig)

    outcomes = store.list_signal_outcomes(limit=5)
    assert len(outcomes) == 1
    assert outcomes[0].pattern_type == "channel_breakout"
    assert outcomes[0].sport == "nba"
    assert outcomes[0].outcome == "win"
    assert outcomes[0].pnl > 0


def test_cooldown_blocks_reentry_after_losing_exit(store):
    broker = PaperBroker(default_count=1, store=store, mode="paper")
    broker.cooldown_after_stop_seconds = 300.0
    ticker = "KXATPMATCH-COOL"

    broker.update_quotes(ticker, yes_bid=0.29, yes_ask=0.30)
    broker.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.30, reason="momentum", pattern_type="momentum",
    ))
    assert f"{ticker}:yes" in broker.positions

    broker.update_quotes(ticker, yes_bid=0.25, yes_ask=0.26)
    broker.handle_signal(Signal(
        signal_type=SignalType.EXIT, ticker=ticker, side="yes",
        price=0.25, reason="Hard stop-loss", pattern_type="momentum",
    ))
    assert f"{ticker}:yes" not in broker.positions
    assert broker._cooldown_until.get(ticker, 0) > 0

    broker.update_quotes(ticker, yes_bid=0.27, yes_ask=0.28)
    result = broker.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.28, reason="momentum re-fire", pattern_type="momentum",
    ))
    assert result is None
    assert f"{ticker}:yes" not in broker.positions


def test_close_position_manually_clears_in_memory_state(store):
    """Manual close must remove the position from both broker and store."""
    broker = PaperBroker(default_count=1, store=store, mode="paper")
    ticker = "KXATPMATCH-MANUAL-CLOSE"
    broker.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
    broker.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.50, reason="entry", pattern_type="momentum",
    ))
    assert f"{ticker}:yes" in broker.positions

    broker.update_quotes(ticker, yes_bid=0.59, yes_ask=0.60)
    trade = broker.close_position_manually(ticker, "yes", reason="user clicked close")
    assert trade is not None
    assert trade.pnl > 0, "Should be profitable: bought 0.50, sold 0.59"
    assert f"{ticker}:yes" not in broker.positions
    # Store should also be clean
    stored = store.list_positions()
    assert all(p.ticker != ticker for p in stored)


def test_close_position_manually_missing_ticker_returns_none(store):
    """Closing a non-existent position must be a no-op, not a crash."""
    broker = PaperBroker(default_count=1, store=store, mode="paper")
    result = broker.close_position_manually("KXNONEXISTENT", "yes")
    assert result is None


def test_realized_pnl_survives_restart(store):
    """Closed-trade P&L must be summed from the store on startup, not zeroed."""
    broker1 = PaperBroker(default_count=1, store=store, mode="paper")
    ticker = "KXNBAGAME-RESTART-PNL"

    broker1.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
    broker1.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.50, reason="entry", pattern_type="momentum",
    ))
    broker1.update_quotes(ticker, yes_bid=0.59, yes_ask=0.60)
    broker1.handle_signal(Signal(
        signal_type=SignalType.EXIT, ticker=ticker, side="yes",
        price=0.60, reason="exit", pattern_type="momentum",
    ))
    expected = broker1.realized_pnl
    assert expected != 0.0, "Test setup: first broker must record P&L"

    broker2 = PaperBroker(default_count=1, store=store, mode="paper")
    assert broker2.realized_pnl == pytest.approx(expected), (
        f"Realized P&L should be restored from store: expected {expected}, "
        f"got {broker2.realized_pnl}"
    )


def test_realized_pnl_isolated_by_mode(store):
    """Paper-mode restart should not pull alerts-mode P&L (or vice versa)."""
    paper = PaperBroker(default_count=1, store=store, mode="paper")
    ticker = "KXNBAGAME-MODE-ISO"
    paper.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
    paper.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.50, reason="paper entry", pattern_type="momentum",
    ))
    paper.update_quotes(ticker, yes_bid=0.59, yes_ask=0.60)
    paper.handle_signal(Signal(
        signal_type=SignalType.EXIT, ticker=ticker, side="yes",
        price=0.60, reason="paper exit", pattern_type="momentum",
    ))

    alerts_broker = PaperBroker(default_count=1, store=store, mode="alerts")
    assert alerts_broker.realized_pnl == pytest.approx(0.0), (
        "Different mode should not inherit paper-mode realized P&L"
    )


def test_cooldown_survives_restart(store):
    """A new PaperBroker should reconstruct active cooldowns from recent
    losing trades in the store. Otherwise a dashboard restart wipes the rule."""
    import time as _t

    broker1 = PaperBroker(default_count=1, store=store, mode="paper")
    broker1.cooldown_after_stop_seconds = 300.0
    ticker = "KXATPMATCH-COOLPERSIST"

    broker1.update_quotes(ticker, yes_bid=0.29, yes_ask=0.30)
    broker1.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.30, reason="momentum", pattern_type="momentum",
    ))
    broker1.update_quotes(ticker, yes_bid=0.25, yes_ask=0.26)
    broker1.handle_signal(Signal(
        signal_type=SignalType.EXIT, ticker=ticker, side="yes",
        price=0.25, reason="Hard stop-loss", pattern_type="momentum",
    ))
    assert broker1._cooldown_until.get(ticker, 0) > _t.time()

    # New broker instance simulating a restart
    broker2 = PaperBroker(default_count=1, store=store, mode="paper")
    broker2.cooldown_after_stop_seconds = 300.0
    assert broker2._cooldown_until.get(ticker, 0) > _t.time(), \
        "Cooldown should be restored from store on restart"

    # And it should still block re-entry
    broker2.update_quotes(ticker, yes_bid=0.27, yes_ask=0.28)
    result = broker2.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.28, reason="momentum re-fire after restart",
        pattern_type="momentum",
    ))
    assert result is None, "Re-entry should be blocked by restored cooldown"


def test_cooldown_not_triggered_on_winning_exit(store):
    broker = PaperBroker(default_count=1, store=store, mode="paper")
    broker.cooldown_after_stop_seconds = 300.0
    ticker = "KXNBAGAME-WIN"

    broker.update_quotes(ticker, yes_bid=0.54, yes_ask=0.55)
    broker.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.55, reason="momentum", pattern_type="momentum",
    ))

    broker.update_quotes(ticker, yes_bid=0.62, yes_ask=0.63)
    broker.handle_signal(Signal(
        signal_type=SignalType.EXIT, ticker=ticker, side="yes",
        price=0.62, reason="Std-dev exit", pattern_type="momentum",
    ))

    assert broker._cooldown_until.get(ticker, 0) == 0
