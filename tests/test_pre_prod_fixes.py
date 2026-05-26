"""Pre-prod fixes uncovered from the Monfils ping-pong analysis.

Three bugs that surfaced when reviewing the dashboard before going to dry-run prod:

  1. Scale-out PnL was being lost from learning attribution. A position that
     scaled out at +$0.23 then trailed out at +$0.28 was being recorded to
     learning as a +$0.28 trade instead of +$0.51, systematically
     under-rewarding patterns that successfully scale out.

  2. ENTER_LONG signals blocked by cooldown/learning/risk were still being
     persisted to the signal log, making it appear that the bot had entered
     trades when it hadn't.

  3. The strategy stayed in IN_POSITION after the broker rejected an entry,
     causing it to emit phantom SCALE_OUT and EXIT signals (no-ops on the
     broker side, but they polluted logs and prevented fresh entries until
     a phantom EXIT triggered).
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.data.trading_store import TradingStore
from src.strategy.signals import Signal, SignalType
from src.strategy.system1 import MarketState, System1Engine, SideState
from src.markets.baseline import BaselineTracker
from src.trading.paper import PaperBroker, PaperPosition
from src.trading.live import LiveBroker


def _make_paper_broker(tmpdir: str) -> tuple[PaperBroker, TradingStore]:
    store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=100.0)
    broker = PaperBroker(store=store, mode="paper", default_count=2)
    broker.update_quotes("KXATPMATCH-TEST", yes_bid=0.30, yes_ask=0.31)
    return broker, store


# ============================================================================
# Bug #1: scale-out PnL must be added to the final exit's learning report
# ============================================================================

def test_scale_out_pnl_added_to_learning_outcome():
    """A position that scales out at +$0.23 and exits at +$0.28 must be
    recorded to the learning outcomes table as +$0.51, not +$0.28."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        # Manually seed an open position at 0.26 (mimicking 1:45:46 entry)
        broker.positions["KXATPMATCH-TEST:yes"] = PaperPosition(
            ticker="KXATPMATCH-TEST", side="yes", count=2,
            entry_price=0.26, opened_at=time.time(),
            entry_signal_id="entry-001",
            pattern_type="channel_breakout", sport="ATP",
        )
        # Scale out: sell 1 of 2 at 0.49
        broker.update_quotes("KXATPMATCH-TEST", yes_bid=0.49, yes_ask=0.50)
        broker.handle_signal(Signal(
            signal_type=SignalType.SCALE_OUT, ticker="KXATPMATCH-TEST",
            side="yes", price=0.49, reason="scale-out", pattern_type="channel_breakout",
            metadata={"fraction": 0.5},
        ))
        pos = broker.positions["KXATPMATCH-TEST:yes"]
        assert pos.count == 1, "1 contract should remain after scale-out"
        # Realized partial PnL should be +$0.23 (0.49 - 0.26 on 1 contract)
        assert abs(pos.realized_partial_pnl - 0.23) < 0.001, (
            f"expected partial PnL +0.23, got {pos.realized_partial_pnl}"
        )
        # Final exit at 0.54 = +$0.28 on 1 contract
        broker.update_quotes("KXATPMATCH-TEST", yes_bid=0.54, yes_ask=0.55)
        broker.handle_signal(Signal(
            signal_type=SignalType.EXIT, ticker="KXATPMATCH-TEST",
            side="yes", price=0.54, reason="trailing stop", pattern_type="channel_breakout",
        ))
        # Check learning outcomes — total trade PnL should be +$0.51
        cur = store._conn.execute(
            "SELECT pnl, pattern_type FROM signal_outcomes WHERE signal_id = ?",
            ("entry-001",),
        ).fetchone()
        assert cur is not None, "expected a signal_outcome row for entry-001"
        # Allow small rounding tolerance from realistic_stop_fill (uses bid 0.54)
        assert cur["pnl"] >= 0.45, (
            f"expected total trade PnL >= 0.45 (scale-out 0.23 + exit ~0.28), "
            f"got {cur['pnl']}"
        )
        store.close()


def test_scale_out_does_not_record_separate_learning_outcome():
    """Scale-out should NOT create its own learning outcome row — only the
    final exit does, with cumulative PnL. Otherwise we'd double-count trades."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        broker.positions["KXATPMATCH-TEST:yes"] = PaperPosition(
            ticker="KXATPMATCH-TEST", side="yes", count=2,
            entry_price=0.26, opened_at=time.time(),
            entry_signal_id="entry-002", pattern_type="channel_breakout", sport="ATP",
        )
        broker.update_quotes("KXATPMATCH-TEST", yes_bid=0.49, yes_ask=0.50)
        broker.handle_signal(Signal(
            signal_type=SignalType.SCALE_OUT, ticker="KXATPMATCH-TEST",
            side="yes", price=0.49, reason="scale-out", pattern_type="channel_breakout",
            metadata={"fraction": 0.5},
        ))
        # No outcome should exist yet — only the scale-out trade itself
        cur = store._conn.execute(
            "SELECT COUNT(*) AS c FROM signal_outcomes WHERE signal_id = ?",
            ("entry-002",),
        ).fetchone()
        assert cur["c"] == 0, (
            "scale-out must not create a separate learning outcome — "
            "only the final exit attributes the full trade PnL"
        )
        store.close()


def test_cooldown_skipped_when_trade_net_profitable_after_scale_out():
    """A trade that scales out for $0.30 profit then trails out at -$0.05 is
    net +$0.25 — cooldown should NOT trigger. The current Monfils ping-pong
    pattern was partly caused by this: scale-out wins were being followed by
    cooldowns triggered on the final flat exit, blocking legitimate re-entries."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        broker.cooldown_after_stop_seconds = 300
        broker.positions["KXATPMATCH-TEST:yes"] = PaperPosition(
            ticker="KXATPMATCH-TEST", side="yes", count=2,
            entry_price=0.30, opened_at=time.time(),
            entry_signal_id="entry-003", pattern_type="momentum", sport="ATP",
            realized_partial_pnl=0.30,  # already scaled out for +0.30
        )
        # Final exit at 0.25 (small loss on remaining 1 contract = -$0.05)
        broker.update_quotes("KXATPMATCH-TEST", yes_bid=0.25, yes_ask=0.26)
        broker.handle_signal(Signal(
            signal_type=SignalType.EXIT, ticker="KXATPMATCH-TEST",
            side="yes", price=0.25, reason="manual close", pattern_type="momentum",
        ))
        # Cooldown should NOT be set — net trade PnL was +$0.25
        cooldown_until = broker._cooldown_until.get("KXATPMATCH-TEST", 0)
        assert cooldown_until <= time.time(), (
            f"cooldown was set despite net-profitable trade (+$0.25 total). "
            f"cooldown_until={cooldown_until}, now={time.time()}"
        )
        store.close()


# ============================================================================
# Bug #2: blocked ENTER_LONG must NOT appear in the signal log as ENTER_LONG
# ============================================================================

def test_cooldown_blocked_entry_logs_only_watch_not_enter_long():
    """When cooldown blocks an ENTER_LONG, the signal log should show ONLY
    a WATCH with the cooldown reason — not both an ENTER_LONG and a WATCH.
    This was the user's confusion on the Monfils 2:36:08 row."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        broker.cooldown_after_stop_seconds = 300
        broker._cooldown_until["KXATPMATCH-TEST"] = time.time() + 200
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.45, reason="2B breakout", pattern_type="double_bottom",
        ))
        rows = store._conn.execute(
            "SELECT signal_type, reason FROM signals WHERE ticker = ?",
            ("KXATPMATCH-TEST",),
        ).fetchall()
        types = [r["signal_type"] for r in rows]
        assert "ENTER_LONG" not in types, (
            f"blocked ENTER_LONG must NOT be persisted to signal log. "
            f"got types: {types}"
        )
        assert any("WATCH" in t for t in types), (
            f"expected at least one WATCH (cooldown block), got types: {types}"
        )
        watch_rows = [r for r in rows if r["signal_type"] == "WATCH"]
        assert any("cooldown" in r["reason"] for r in watch_rows), (
            "expected WATCH reason to mention 'cooldown'"
        )
        store.close()


def test_already_in_position_blocks_log_only_watch():
    """ENTER_LONG when already in position: same dedup logic — only a WATCH."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        broker.positions["KXATPMATCH-TEST:yes"] = PaperPosition(
            ticker="KXATPMATCH-TEST", side="yes", count=1,
            entry_price=0.30, opened_at=time.time(),
            entry_signal_id="x", pattern_type="momentum", sport="ATP",
        )
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.35, reason="2B breakout", pattern_type="double_bottom",
        ))
        rows = store._conn.execute(
            "SELECT signal_type FROM signals WHERE ticker = ?", ("KXATPMATCH-TEST",),
        ).fetchall()
        types = [r["signal_type"] for r in rows]
        assert "ENTER_LONG" not in types, (
            f"already-in-position block must not persist ENTER_LONG, got: {types}"
        )
        store.close()


def test_successful_entry_still_logs_enter_long():
    """Confirm we didn't break the happy path — a passing entry must still
    persist its ENTER_LONG signal so the dashboard shows it correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        trade = broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.30, reason="2B breakout", pattern_type="double_bottom",
        ))
        assert trade is not None, "successful entry must produce a trade"
        rows = store._conn.execute(
            "SELECT signal_type FROM signals WHERE ticker = ?", ("KXATPMATCH-TEST",),
        ).fetchall()
        types = [r["signal_type"] for r in rows]
        assert "ENTER_LONG" in types, (
            f"successful entry must log an ENTER_LONG signal, got: {types}"
        )
        store.close()


# ============================================================================
# Bug #3: rejected entries must reset strategy state
# ============================================================================

def test_blocked_entry_marks_last_entry_rejected_for_engine():
    """The broker must set last_entry_rejected so the engine can tell the
    strategy to roll back. Without this, strategy stays IN_POSITION."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        broker._cooldown_until["KXATPMATCH-TEST"] = time.time() + 200
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.45, reason="2B breakout", pattern_type="momentum",
        ))
        assert broker.last_entry_rejected == ("KXATPMATCH-TEST", "yes"), (
            f"expected last_entry_rejected=(KXATPMATCH-TEST, yes), "
            f"got {broker.last_entry_rejected}"
        )
        store.close()


def test_successful_entry_clears_last_entry_rejected():
    """Successful entries must NOT leave last_entry_rejected set, otherwise
    the engine would incorrectly reset strategy state on a real position."""
    with tempfile.TemporaryDirectory() as tmpdir:
        broker, store = _make_paper_broker(tmpdir)
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.30, reason="2B breakout", pattern_type="momentum",
        ))
        assert broker.last_entry_rejected is None, (
            f"successful entry should leave last_entry_rejected=None, "
            f"got {broker.last_entry_rejected}"
        )
        store.close()


def test_strategy_reject_entry_rolls_back_state():
    """System1Engine.reject_entry must reset peak/trough/scale_out_fired and
    move state from IN_POSITION back to BASELINE_SET — otherwise the strategy
    keeps emitting phantom SCALE_OUT and EXIT signals."""
    strategy = System1Engine(baseline_tracker=BaselineTracker(), pattern_params={})
    side_state = strategy._get_side_state("KXATPMATCH-TEST", "yes")
    side_state.state = MarketState.IN_POSITION
    side_state.entry_price = 0.50
    side_state.peak_price = 0.65
    side_state.trough_price = 0.45
    side_state.scale_out_fired = True
    strategy.reject_entry("KXATPMATCH-TEST", "yes")
    assert side_state.state == MarketState.BASELINE_SET, (
        f"expected BASELINE_SET after reject_entry, got {side_state.state}"
    )
    assert side_state.entry_price is None
    assert side_state.peak_price is None
    assert side_state.trough_price is None
    assert side_state.scale_out_fired is False


def test_strategy_reject_entry_noop_when_not_in_position():
    """reject_entry should be safe to call even when strategy isn't IN_POSITION
    (e.g. WATCH-only state) — it must not corrupt the BASELINE/PATTERN state."""
    strategy = System1Engine(baseline_tracker=BaselineTracker(), pattern_params={})
    side_state = strategy._get_side_state("KXATPMATCH-TEST", "yes")
    side_state.state = MarketState.PATTERN_FORMING
    side_state.last_pattern = "2B_below_baseline"
    strategy.reject_entry("KXATPMATCH-TEST", "yes")
    assert side_state.state == MarketState.PATTERN_FORMING, (
        f"reject_entry must not touch non-IN_POSITION state, got {side_state.state}"
    )
    assert side_state.last_pattern == "2B_below_baseline"


# ============================================================================
# Live broker mirror coverage
# ============================================================================

def test_live_broker_blocked_entry_marks_rejected():
    """LiveBroker must mirror PaperBroker's last_entry_rejected behavior so
    dry-run / live trading also resets strategy state on broker rejection."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=100.0)
        client = MagicMock()
        client.get_balance.return_value = {"balance": 10000}
        client.get_positions.return_value = {"market_positions": []}
        broker = LiveBroker(
            client=client, store=store, dry_run=True,
            live_enabled=False, default_count=1,
            cooldown_after_stop_seconds=300,
        )
        broker._cooldown_until["KXATPMATCH-TEST"] = time.time() + 200
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.45, reason="entry", pattern_type="momentum",
        ))
        assert broker.last_entry_rejected == ("KXATPMATCH-TEST", "yes")
        store.close()


def test_live_broker_blocked_entry_logs_only_watch():
    """Live broker mirror — blocked entries must not pollute the signal log."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=100.0)
        client = MagicMock()
        client.get_balance.return_value = {"balance": 10000}
        client.get_positions.return_value = {"market_positions": []}
        broker = LiveBroker(
            client=client, store=store, dry_run=True,
            live_enabled=False, default_count=1,
            cooldown_after_stop_seconds=300,
        )
        broker._cooldown_until["KXATPMATCH-TEST"] = time.time() + 200
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.45, reason="entry", pattern_type="momentum",
        ))
        rows = store._conn.execute(
            "SELECT signal_type FROM signals WHERE ticker = ?",
            ("KXATPMATCH-TEST",),
        ).fetchall()
        types = [r["signal_type"] for r in rows]
        assert "ENTER_LONG" not in types
        client.create_order.assert_not_called()
        store.close()
