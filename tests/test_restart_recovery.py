"""Tests for restart-safety guarantees.

These verify that the bot can be restarted without losing the protection
that the strategy provides over already-open positions.
"""

from __future__ import annotations

import time

import pytest

from src.data.price_store import PriceStore
from src.data.trading_store import TradingStore
from src.markets.baseline import BaselineTracker
from src.strategy.signals import SignalType
from src.strategy.system1 import MarketState, System1Engine


DB_PARAMS = {
    "lookback_ticks": 60,
    "max_time_between_bottoms_seconds": 3600,
    "min_bounce_pct": 0.01,
    "breakout_confirm_pct": 0.003,
    "min_ticks_between_bottoms": 2,
}


@pytest.fixture
def store(tmp_path):
    s = TradingStore(str(tmp_path / "trading.db"), initial_bankroll=1000.0)
    yield s
    s.close()


def test_price_store_warm_loads_history_on_restart(tmp_path):
    """A new PriceStore pointing at an existing DB must rehydrate ticks."""
    db_path = tmp_path / "prices.db"
    store1 = PriceStore(sqlite_path=str(db_path))
    ts = time.time()
    for i in range(20):
        store1.add("KXATPMATCH-TEST", 0.50 + i * 0.01, ts + i)
    assert len(store1.get_prices("KXATPMATCH-TEST")) == 20

    # New PriceStore simulating a restart
    store2 = PriceStore(sqlite_path=str(db_path))
    prices = store2.get_prices("KXATPMATCH-TEST")
    assert len(prices) == 20, "Recent ticks should be loaded into memory on init"
    assert prices[0] == pytest.approx(0.50)
    assert prices[-1] == pytest.approx(0.69)


def test_price_store_warm_load_respects_max_ticks(tmp_path):
    """The warm-load must cap at max_ticks_in_memory."""
    db_path = tmp_path / "prices.db"
    store1 = PriceStore(sqlite_path=str(db_path), max_ticks_in_memory=10)
    ts = time.time()
    for i in range(50):
        store1.add("KXTEST", 0.5, ts + i)

    store2 = PriceStore(sqlite_path=str(db_path), max_ticks_in_memory=10)
    assert len(store2.get_prices("KXTEST")) == 10


def test_strategy_can_exit_restored_position(store):
    """After restart, the strategy should be able to exit a restored position.

    This verifies the combined exit logic (hard stop / ceiling / trail) all
    work on positions that were not opened in the current process.
    """
    engine = System1Engine(
        baseline_tracker=BaselineTracker(),
        pattern_params={"double_bottom": DB_PARAMS},
        std_dev_window=10,
        std_dev_exit_multiplier=1.0,
        min_price_ticks=10,
        max_yes_exit_price=0.90,
    )
    price_store = PriceStore()
    ticker = "KXATPMATCH-RESTORED"
    entry = 0.69
    current = 0.86

    # Simulate the sync that engine._sync_strategy_with_open_positions does
    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = max(entry, current)
    s.trough_price = entry
    s.last_pattern = "restored"
    engine.baseline_tracker.ensure_from_price(ticker, "yes", entry, ticker)

    # Feed enough recent prices so evaluate() doesn't bail
    ts = time.time()
    for i in range(15):
        price_store.add(ticker, current, ts + i)

    # Drive price to the 90¢ hard ceiling
    for i, p in enumerate([0.88, 0.89, 0.90, 0.91]):
        price_store.add(ticker, p, ts + 100 + i)

    signals = engine.evaluate(ticker, "yes", price_store)
    exits = [sig for sig in signals if sig.signal_type == SignalType.EXIT]
    assert len(exits) == 1
    assert "Hard ceiling" in exits[0].reason


def test_position_store_persists_peak_price(tmp_path):
    """upsert_position should write peak/trough and survive a TradingStore restart."""
    db_path = str(tmp_path / "trading.db")
    s1 = TradingStore(db_path)
    s1.upsert_position(
        pos_key="KXATPMATCH-TEST:yes",
        ticker="KXATPMATCH-TEST",
        side="yes",
        count=1,
        entry_price=0.69,
        current_price=0.86,
        unrealized_pnl=0.17,
        opened_at=time.time(),
        peak_price=0.90,
        trough_price=0.69,
    )
    s1.close()

    s2 = TradingStore(db_path)
    positions = s2.list_positions()
    s2.close()
    assert len(positions) == 1
    assert positions[0].peak_price == pytest.approx(0.90)
    assert positions[0].trough_price == pytest.approx(0.69)


def test_upsert_preserves_existing_peak_when_zero(tmp_path):
    """A subsequent upsert that omits peak_price must not clobber it."""
    db_path = str(tmp_path / "trading.db")
    s = TradingStore(db_path)
    pos_key = "KXATPMATCH-TEST:yes"
    s.upsert_position(
        pos_key=pos_key, ticker="KXATPMATCH-TEST", side="yes", count=1,
        entry_price=0.50, current_price=0.65, unrealized_pnl=0.15,
        opened_at=time.time(), peak_price=0.70, trough_price=0.50,
    )
    # Mimic broker._sync_positions_to_store which doesn't know peak
    s.upsert_position(
        pos_key=pos_key, ticker="KXATPMATCH-TEST", side="yes", count=1,
        entry_price=0.50, current_price=0.60, unrealized_pnl=0.10,
        opened_at=time.time(),
    )
    p = s.list_positions()[0]
    s.close()
    assert p.peak_price == pytest.approx(0.70), \
        "Peak must be preserved when re-upserting without it"


def test_paper_mode_bankroll_uses_virtual_not_kalshi(tmp_path):
    """Paper mode must show initial + realized + unrealized, never live balance."""
    s = TradingStore(str(tmp_path / "trading.db"), initial_bankroll=1000.0)
    s.set_state("mode", "paper")
    s.set_state("realized_pnl", "-12.34")
    s.set_live_balance(50.00)  # Real Kalshi balance — should be ignored in paper

    snap = s.snapshot()
    s.close()
    assert snap["mode"] == "paper"
    assert snap["bankroll"] == pytest.approx(987.66), (
        f"Paper bankroll should be 1000 + (-12.34) = 987.66, got {snap['bankroll']}"
    )
    # kalshi_balance is still surfaced for informational purposes,
    # but the headline bankroll figure must be the paper number.
    assert snap["kalshi_balance"] == pytest.approx(50.0)


def test_live_mode_bankroll_uses_kalshi(tmp_path):
    """Live mode must show the actual Kalshi account balance."""
    s = TradingStore(str(tmp_path / "trading.db"), initial_bankroll=1000.0)
    s.set_state("mode", "live")
    s.set_state("realized_pnl", "-12.34")
    s.set_live_balance(50.00)

    snap = s.snapshot()
    s.close()
    assert snap["mode"] == "live"
    assert snap["bankroll"] == pytest.approx(50.0), (
        "Live mode should use the real Kalshi balance"
    )


def test_pattern_attribution_survives_restart(tmp_path):
    """The learning gate must see the original pattern after restart-and-exit.

    Before the fix: restored positions had pattern_type='', so any subsequent
    exit recorded signal_outcomes with empty pattern_type — silently corrupting
    win-rate stats for the actual pattern. This test ensures pattern_type and
    sport are preserved end-to-end across a restart cycle.
    """
    from src.strategy.signals import Signal, SignalType
    from src.trading.paper import PaperBroker

    db_path = str(tmp_path / "trading.db")
    store1 = TradingStore(db_path, initial_bankroll=1000.0)
    broker1 = PaperBroker(default_count=1, store=store1, mode="paper")
    ticker = "KXATPMATCH-LEARN"

    broker1.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
    broker1.handle_signal(Signal(
        signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
        price=0.50, reason="momentum entry", pattern_type="momentum",
    ))
    assert broker1.positions[f"{ticker}:yes"].pattern_type == "momentum"
    store1.close()

    # Simulate dashboard restart: fresh broker reading the same store
    store2 = TradingStore(db_path, initial_bankroll=1000.0)
    broker2 = PaperBroker(default_count=1, store=store2, mode="paper")
    restored = broker2.positions.get(f"{ticker}:yes")
    assert restored is not None
    assert restored.pattern_type == "momentum", (
        "Pattern must survive restart — otherwise learning gets corrupted"
    )

    # Close it and verify the outcome carries the right pattern
    broker2.update_quotes(ticker, yes_bid=0.39, yes_ask=0.40)
    broker2.handle_signal(Signal(
        signal_type=SignalType.EXIT, ticker=ticker, side="yes",
        price=0.40, reason="stop hit", pattern_type="momentum",
    ))
    outcomes = store2.list_signal_outcomes(limit=10, pattern_type="momentum")
    store2.close()
    assert len(outcomes) == 1
    assert outcomes[0].pattern_type == "momentum"


def test_migration_adds_columns_to_old_schema(tmp_path):
    """An existing positions table without peak columns must be migrated."""
    import sqlite3
    db_path = str(tmp_path / "trading.db")
    # Create a legacy positions table (old schema, no peak/trough columns)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE positions (pos_key TEXT PRIMARY KEY, ticker TEXT, side TEXT,"
        " count INTEGER, entry_price REAL, current_price REAL DEFAULT 0,"
        " unrealized_pnl REAL DEFAULT 0, opened_at REAL)"
    )
    conn.execute(
        "INSERT INTO positions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("X:yes", "X", "yes", 1, 0.5, 0.6, 0.1, time.time()),
    )
    conn.commit()
    conn.close()

    s = TradingStore(db_path)
    cols = {r["name"] for r in s._conn.execute("PRAGMA table_info(positions)")}
    assert "peak_price" in cols
    assert "trough_price" in cols
    # Existing position should still be readable
    positions = s.list_positions()
    s.close()
    assert len(positions) == 1
    assert positions[0].peak_price == 0.0


def test_strategy_protects_unrealized_gains_after_sync():
    """Verify breakeven floor activates on a restored position with peak above entry."""
    engine = System1Engine(
        baseline_tracker=BaselineTracker(),
        pattern_params={"double_bottom": DB_PARAMS},
        std_dev_window=5,
        std_dev_exit_multiplier=1.0,
        min_price_ticks=10,
        breakeven_after_gain=0.05,
        lock_in_after_gain=0.10,
        lock_in_amount=0.05,
        scale_out_enabled=False,  # isolate trailing-stop behavior in this test
    )
    price_store = PriceStore()
    ticker = "KXATPMATCH-GAINS"
    entry = 0.60
    peak = 0.75  # +15¢ — lock-in floor active

    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = peak
    s.trough_price = entry
    s.last_pattern = "restored"
    engine.baseline_tracker.ensure_from_price(ticker, "yes", entry, ticker)

    ts = time.time()
    # Need volatile-enough history that the trailing stop isn't already triggered
    for i, p in enumerate([0.72, 0.74, 0.75, 0.73, 0.72, 0.71, 0.70, 0.69, 0.68, 0.67, 0.66, 0.65]):
        price_store.add(ticker, p, ts + i)

    signals = engine.evaluate(ticker, "yes", price_store)
    exits = [sig for sig in signals if sig.signal_type == SignalType.EXIT]
    assert len(exits) == 1, "Trailing exit should fire as price retraces"
    # Must lock in at least the configured 5¢ above entry
    assert exits[0].price >= 0.65, (
        f"Lock-in floor (entry 0.60 + 0.05) must hold, got exit @ {exits[0].price:.4f}"
    )
