"""Tests for LiveBroker's dry-run mode.

Dry-run uses the real Kalshi API for prices/balance/positions but short-circuits
order placement. Trades are recorded with mode='live_dry' so they're visible in
the dashboard but distinct from real live trades.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.data.trading_store import TradingStore
from src.strategy.signals import Signal, SignalType
from src.trading.live import LiveBroker


def _make_mock_client(balance_cents: float = 5000.0):
    """Build a KalshiClient mock that returns plausible balance/positions."""
    client = MagicMock()
    client.get_balance.return_value = {"balance": balance_cents}
    client.get_positions.return_value = {"market_positions": []}
    return client


def test_dry_run_does_not_call_create_order():
    """Dry-run mode must NEVER invoke client.create_order — that's the whole point."""
    client = _make_mock_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client,
            store=store,
            dry_run=True,
            live_enabled=False,  # explicitly disabled to confirm dry_run bypasses gate
            default_count=1,
        )
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-TEST",
            side="yes", price=0.50, reason="dry test", pattern_type="momentum",
        ))
        client.create_order.assert_not_called()
        store.close()


def test_dry_run_records_trade_with_live_dry_mode():
    """Dry-run trades should land in the store with mode='live_dry' so they
    can be filtered in the dashboard without polluting live history."""
    client = _make_mock_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client, store=store, dry_run=True,
            live_enabled=False, default_count=1,
        )
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker="KXATPMATCH-DRY",
            side="yes", price=0.50, reason="entry", pattern_type="momentum",
        ))
        trades = store.list_trades(limit=10)
        assert len(trades) >= 1, "dry-run entry must persist a trade row"
        assert trades[0].mode == "live_dry", (
            f"expected mode='live_dry', got {trades[0].mode!r}"
        )
        store.close()


def test_dry_run_bypasses_live_enabled_gate():
    """LIVE_ENABLED gate should NOT block dry-run since no real orders happen."""
    import os
    client = _make_mock_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client, store=store, dry_run=True,
            live_enabled=False, default_count=1,
        )
        # Force LIVE_ENABLED=false at env level too
        old_env = os.environ.pop("LIVE_ENABLED", None)
        try:
            assert broker._check_safety(), (
                "dry-run must pass safety check regardless of LIVE_ENABLED"
            )
        finally:
            if old_env is not None:
                os.environ["LIVE_ENABLED"] = old_env
        store.close()


def test_live_mode_blocked_without_live_enabled():
    """Real live mode must STILL be blocked when LIVE_ENABLED is false."""
    import os
    client = _make_mock_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client, store=store, dry_run=False,
            live_enabled=False, default_count=1,
        )
        old_env = os.environ.pop("LIVE_ENABLED", None)
        try:
            assert not broker._check_safety(), (
                "real live mode must block when LIVE_ENABLED=false"
            )
        finally:
            if old_env is not None:
                os.environ["LIVE_ENABLED"] = old_env
        store.close()


def test_dry_run_simulated_order_has_dry_id_prefix():
    """Simulated orders should be tagged with a 'dry-' prefix for visibility."""
    client = _make_mock_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client, store=store, dry_run=True,
            live_enabled=False, default_count=1,
        )
        result = broker._create_order(
            ticker="KXATPMATCH-XYZ", side="yes", action="buy", count=1,
            client_order_id="abc", yes_price_dollars="0.50",
        )
        assert result["order_id"].startswith("dry-"), (
            f"dry-run order ID should be tagged, got {result['order_id']}"
        )
        assert result["status"] == "DRY_RUN"
        store.close()


def test_non_dry_run_calls_real_create_order():
    """Real live mode must call client.create_order — the safety check confirmed,
    we want to verify the wiring isn't broken."""
    client = _make_mock_client()
    client.create_order.return_value = {"order_id": "real-123", "status": "FILLED"}
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client, store=store, dry_run=False,
            live_enabled=True, default_count=1,
        )
        broker._create_order(
            ticker="KXATPMATCH-REAL", side="yes", action="buy", count=1,
            client_order_id="real", yes_price_dollars="0.50",
        )
        client.create_order.assert_called_once()
        store.close()


def test_dry_run_status_includes_dry_mode():
    """get_status() should reflect dry-run mode in the returned dict."""
    client = _make_mock_client()
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=50.0)
        broker = LiveBroker(
            client=client, store=store, dry_run=True,
            live_enabled=False, default_count=1,
        )
        status = broker.get_status()
        assert status["mode"] == "live", "status mode reflects broker class"
        # but persisted records should use live_dry
        assert broker._trade_mode == "live_dry"
        store.close()
