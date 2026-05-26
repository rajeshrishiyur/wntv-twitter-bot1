"""Tests for TradingStore.reset_trading_data — clean-slate workflow.

Used after a bug fix where historical learning data was misattributed.
The reset must wipe trade/position/signal/learning history while preserving
schema, market_titles cache, and bot config.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from src.data.trading_store import TradingStore


def _seed_test_data(store: TradingStore) -> None:
    """Populate the DB with a few rows in each table so we can confirm wipe."""
    store.upsert_position(
        pos_key="K-A:yes", ticker="K-A", side="yes", count=1,
        entry_price=0.30, current_price=0.32, unrealized_pnl=0.02,
        opened_at=time.time(), pattern_type="momentum", sport="ATP",
        entry_signal_id="seed-1",
    )
    store.add_trade(
        trade_id="t1", ticker="K-A", side="yes", action="buy",
        count=1, price=0.30, pnl=0.0, timestamp=time.time(),
        mode="paper", signal_type="ENTER_LONG", reason="test",
    )
    store.add_signal(
        signal_id="s1", ticker="K-A", signal_type="ENTER_LONG",
        side="yes", price=0.30, reason="test", pattern_type="momentum",
        timestamp=time.time(), mode="paper",
    )
    store.record_signal_outcome(
        outcome_id="o1", signal_id="s1", ticker="K-A", sport="ATP",
        pattern_type="momentum", entry_price=0.30, exit_price=0.40,
        pnl=0.10, entry_timestamp=time.time(), exit_timestamp=time.time(),
        exit_reason="test exit",
    )
    store.upsert_market_title("K-A", "Test Match")
    store.set_state("realized_pnl", "5.50")


def test_reset_wipes_trading_history():
    """Reset must clear positions/trades/signals/signal_outcomes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        _seed_test_data(store)

        result = store.reset_trading_data()

        assert result["positions"] == 1
        assert result["trades"] == 1
        assert result["signals"] == 1
        assert result["signal_outcomes"] == 1

        # All wiped
        for table in ("positions", "trades", "signals", "signal_outcomes"):
            cnt = store._conn.execute(f"SELECT COUNT(*) c FROM {table}").fetchone()["c"]
            assert cnt == 0, f"{table} should be empty after reset, got {cnt}"
        store.close()


def test_reset_preserves_market_titles():
    """Cached market titles take a long time to rebuild — preserve them."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        _seed_test_data(store)
        assert store.get_market_title("K-A") == "Test Match"

        store.reset_trading_data()

        assert store.get_market_title("K-A") == "Test Match", (
            "reset must preserve the market_titles cache"
        )
        store.close()


def test_reset_resets_realized_pnl_to_zero():
    """A fresh start means realized_pnl=$0.00."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        store.set_state("realized_pnl", "12.34")

        store.reset_trading_data()

        assert float(store.get_state("realized_pnl") or 0) == 0.0
        store.close()


def test_reset_preserves_initial_bankroll_by_default():
    """If --bankroll isn't passed, the existing bankroll setting is preserved."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=2500.0)

        store.reset_trading_data()  # no override

        assert float(store.get_state("initial_bankroll")) == 2500.0
        store.close()


def test_reset_can_change_initial_bankroll():
    """--bankroll override sets a new starting bankroll."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)

        store.reset_trading_data(initial_bankroll=500.0)

        assert float(store.get_state("initial_bankroll")) == 500.0
        assert store.initial_bankroll == 500.0
        store.close()


def test_reset_clears_live_balance():
    """Stale Kalshi balance from a prior session shouldn't survive a reset
    — otherwise the dashboard could show old prod numbers in paper mode."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        store.set_state("live_balance", "47.50")

        store.reset_trading_data()

        assert (store.get_state("live_balance") or "") == ""
        store.close()


def test_reset_snapshot_is_clean():
    """The dashboard snapshot after reset should reflect a fresh starting state."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        _seed_test_data(store)

        store.reset_trading_data()
        snap = store.snapshot()

        assert snap["realized_pnl"] == 0.0
        assert snap["unrealized_pnl"] == 0.0
        assert snap["bankroll"] == 1000.0
        assert snap["open_positions"] == 0
        assert snap["positions"] == []
        assert snap["trades"] == []
        store.close()
