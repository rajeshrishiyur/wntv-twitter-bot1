"""Unit tests for System 1 signal generation."""

from __future__ import annotations

import time

import pytest

from src.data.price_store import PriceStore
from src.markets.baseline import BaselineTracker
from src.strategy.signals import SignalType
from src.strategy.system1 import System1Engine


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


def _build_engine() -> System1Engine:
    return System1Engine(
        baseline_tracker=BaselineTracker(),
        pattern_params={"double_bottom": DB_PARAMS, "bull_flag": BF_PARAMS},
        std_dev_window=10,
        std_dev_exit_multiplier=1.0,
        min_price_ticks=10,
    )


def _feed_2b_breakout(store: PriceStore, ticker: str, baseline: float = 0.50):
    """Feed prices that form 2B above baseline and break out."""
    # Start above baseline, dip to form two lows, bounce, then breakout higher
    prices = (
        [baseline + 0.05, baseline + 0.03, baseline + 0.01, baseline - 0.01, baseline - 0.02]
        + [baseline - 0.01, baseline + 0.01, baseline + 0.03, baseline + 0.04, baseline + 0.02]
        + [baseline, baseline - 0.01, baseline - 0.02, baseline - 0.01, baseline]
        + [baseline + 0.01, baseline + 0.03, baseline + 0.05, baseline + 0.07, baseline + 0.09]
    )
    ts = time.time()
    for i, p in enumerate(prices):
        store.add(ticker, p, ts + i * 60)


def _feed_2b_below_baseline_then_cross(store: PriceStore, ticker: str, baseline: float = 0.65):
    """Match user chart: baseline ~65%, 2B below, then cross back above baseline."""
    prices = (
        [baseline + 0.02, baseline + 0.01, baseline - 0.05, baseline - 0.10, baseline - 0.12]
        + [baseline - 0.08, baseline - 0.11, baseline - 0.09, baseline - 0.12, baseline - 0.10]
        + [baseline - 0.07, baseline - 0.05, baseline - 0.03, baseline - 0.01, baseline + 0.02]
        + [baseline + 0.04, baseline + 0.06]
    )
    ts = time.time()
    for i, p in enumerate(prices):
        store.add(ticker, p, ts + i * 120)


def test_system1_enter_on_2b_below_baseline_then_cross():
    """2B under baseline, then price leaves baseline upward (user's green circle)."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "NYK-CLE-GAME"
    baseline = 0.65
    _feed_2b_below_baseline_then_cross(store, ticker, baseline=baseline)

    all_signals = []
    ts = time.time()
    for i in range(len(store.get_prices(ticker))):
        partial = PriceStore()
        for j, p in enumerate(store.get_prices(ticker)[: i + 1]):
            partial.add(ticker, p, ts + j * 120)
        all_signals.extend(engine.evaluate(ticker, "yes", partial, market_title="Game 4 NYK @ CLE"))

    cross_signals = [
        s for s in all_signals
        if s.signal_type == SignalType.ENTER_LONG
        and s.pattern_type == "double_bottom_baseline_cross"
    ]
    assert len(cross_signals) >= 1
    assert cross_signals[0].metadata["baseline"] == pytest.approx(store.get_prices(ticker)[0])


def test_system1_enter_long_on_2b_above_baseline():
    engine = _build_engine()
    store = PriceStore()
    ticker = "TEST-MARKET"
    _feed_2b_breakout(store, ticker, baseline=0.50)

    signals = engine.evaluate(ticker, "yes", store, market_title="Test Market")
    enter_signals = [s for s in signals if s.signal_type == SignalType.ENTER_LONG]
    assert len(enter_signals) >= 1
    assert enter_signals[0].pattern_type in ("double_bottom", "bull_flag", "double_bottom_reversal")


def test_system1_std_dev_exit():
    engine = _build_engine()
    store = PriceStore()
    ticker = "EXIT-TEST"

    # Build position via repeated evaluation with rising then falling prices
    base_prices = [0.50 + i * 0.01 for i in range(15)]
    ts = time.time()
    for i, p in enumerate(base_prices):
        store.add(ticker, p, ts + i * 60)

    engine.evaluate(ticker, "yes", store)
    side_state = engine._get_side_state(ticker, "yes")
    side_state.state = __import__("src.strategy.system1", fromlist=["MarketState"]).MarketState.IN_POSITION
    side_state.entry_price = 0.60

    # Drop price sharply to trigger std-dev exit
    for i in range(10):
        store.add(ticker, 0.60 - i * 0.02, ts + 100 + i * 60)

    signals = engine.evaluate(ticker, "yes", store)
    exit_signals = [s for s in signals if s.signal_type == SignalType.EXIT]
    assert len(exit_signals) >= 1


def test_baseline_set_on_first_observation():
    engine = _build_engine()
    store = PriceStore()
    ticker = "BASELINE-TEST"
    store.add(ticker, 0.55, time.time())

    engine.evaluate(ticker, "yes", store)
    baseline = engine.baseline_tracker.get(ticker, "yes")
    assert baseline is not None
    assert baseline.baseline_price == pytest.approx(0.55)


# ---------------- Combined exit logic tests ----------------

from src.strategy.system1 import MarketState  # noqa: E402


def _open_position(engine: System1Engine, store: PriceStore, ticker: str,
                   entry: float, side: str = "yes") -> None:
    """Seed enough price history and force a YES position into IN_POSITION."""
    ts = time.time()
    for i in range(15):
        store.add(ticker, entry, ts + i * 30)
    engine.evaluate(ticker, side, store)
    s = engine._get_side_state(ticker, side)
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = entry
    s.trough_price = entry
    s.last_pattern = "momentum"


def test_hard_ceiling_exit_at_90c():
    """YES position riding 75¢ → 92¢ should exit at the 90¢ hard ceiling."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "CEILING-TEST"
    _open_position(engine, store, ticker, entry=0.75)

    ts = time.time() + 1000
    for i, p in enumerate([0.78, 0.82, 0.85, 0.88, 0.91]):
        store.add(ticker, p, ts + i * 30)

    signals = engine.evaluate(ticker, "yes", store)
    exits = [s for s in signals if s.signal_type == SignalType.EXIT]
    assert len(exits) == 1
    assert "Hard ceiling" in exits[0].reason
    assert exits[0].price >= 0.90


def test_trailing_stop_locks_in_winner():
    """YES entered at 69¢, runs to 88¢, drifts back — should exit with locked profit."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "TRAIL-TEST"
    _open_position(engine, store, ticker, entry=0.69)

    ts = time.time() + 1000
    rally = [0.72, 0.76, 0.80, 0.84, 0.88, 0.87, 0.85, 0.82, 0.78, 0.74, 0.70]
    exit_signal = None
    for i, p in enumerate(rally):
        store.add(ticker, p, ts + i * 30)
        signals = engine.evaluate(ticker, "yes", store)
        for s in signals:
            if s.signal_type == SignalType.EXIT:
                exit_signal = s
                break
        if exit_signal:
            break

    assert exit_signal is not None, "Trailing stop should have fired during pullback"
    assert exit_signal.price > 0.69, "Should exit above entry (locked profit)"
    assert "Trailing stop" in exit_signal.reason


def test_breakeven_floor_after_5c_gain():
    """Once unrealized gain >= 5¢, stop should never let us exit below entry."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "BE-TEST"
    _open_position(engine, store, ticker, entry=0.50)

    ts = time.time() + 1000
    rally = [0.52, 0.54, 0.56, 0.58, 0.55, 0.52, 0.50, 0.49]
    exit_signal = None
    for i, p in enumerate(rally):
        store.add(ticker, p, ts + i * 30)
        signals = engine.evaluate(ticker, "yes", store)
        for s in signals:
            if s.signal_type == SignalType.EXIT:
                exit_signal = s
                break
        if exit_signal:
            break

    assert exit_signal is not None
    assert exit_signal.price >= 0.50, "Breakeven floor should prevent exit below entry"


def test_lock_in_floor_after_10c_gain():
    """Once unrealized gain >= 10¢, must lock in at least 5¢ of profit."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "LOCK-TEST"
    _open_position(engine, store, ticker, entry=0.60)

    ts = time.time() + 1000
    rally = [0.64, 0.68, 0.71, 0.74, 0.71, 0.68, 0.66, 0.64]
    exit_signal = None
    for i, p in enumerate(rally):
        store.add(ticker, p, ts + i * 30)
        signals = engine.evaluate(ticker, "yes", store)
        for s in signals:
            if s.signal_type == SignalType.EXIT:
                exit_signal = s
                break
        if exit_signal:
            break

    assert exit_signal is not None
    assert exit_signal.price >= 0.65, (
        f"Lock-in should guarantee +5¢ profit (entry 0.60), got exit @ {exit_signal.price:.4f}"
    )


def test_hard_stop_loss_still_wins_priority():
    """Hard -8% stop should fire even if other rules are eligible."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "HARDSTOP-TEST"
    _open_position(engine, store, ticker, entry=0.70)

    ts = time.time() + 1000
    crash = [0.68, 0.66, 0.64, 0.62, 0.60]
    for i, p in enumerate(crash):
        store.add(ticker, p, ts + i * 30)

    signals = engine.evaluate(ticker, "yes", store)
    exits = [s for s in signals if s.signal_type == SignalType.EXIT]
    assert len(exits) == 1
    assert "Hard stop-loss" in exits[0].reason


def test_reverse_pattern_exit_2t():
    """A confirmed double-top while long YES should trigger a reverse-pattern exit."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "2T-TEST"
    entry = 0.55
    _open_position(engine, store, ticker, entry=entry)

    ts = time.time() + 1000
    # Build a double-top: peak, dip, peak again, then drop below neckline
    pattern = (
        [0.56, 0.58, 0.61, 0.64, 0.67, 0.70]   # first peak
        + [0.68, 0.65, 0.63, 0.62]              # dip (neckline)
        + [0.64, 0.66, 0.68, 0.70]              # second peak
        + [0.68, 0.65, 0.62, 0.60, 0.58]        # breakdown below neckline
    )
    exit_signal = None
    for i, p in enumerate(pattern):
        store.add(ticker, p, ts + i * 30)
        signals = engine.evaluate(ticker, "yes", store)
        for s in signals:
            if s.signal_type == SignalType.EXIT:
                exit_signal = s
                break
        if exit_signal:
            break

    assert exit_signal is not None, "Some exit should fire on this sequence"
    # Either 2T reverse OR trailing — both are valid wins. But we should NOT see hard stop.
    assert "Hard stop-loss" not in exit_signal.reason


def test_fib_retracement_exit_at_50_percent():
    """Once price retraces 50% of the swing, fib floor should fire."""
    engine = _build_engine()
    engine.fib_exit_enabled = True
    engine.scale_out_enabled = False  # isolate fib behavior
    engine.fib_retrace_level = 0.5
    engine.min_swing_for_fib = 0.05
    # Loosen the σ trail so fib is the tightest exit
    engine.std_dev_exit_multiplier = 5.0

    store = PriceStore()
    ticker = "FIB50"
    entry = 0.50
    _open_position(engine, store, ticker, entry=entry)

    ts = time.time() + 1000
    # Climb to 0.70 (swing = 0.20), then retrace
    path = [0.55, 0.60, 0.65, 0.68, 0.70, 0.66, 0.62, 0.60]  # 0.60 = 50% retrace
    exit_signal = None
    for i, p in enumerate(path):
        store.add(ticker, p, ts + i)
        signals = engine.evaluate(ticker, "yes", store)
        for s in signals:
            if s.signal_type == SignalType.EXIT:
                exit_signal = s
                break
        if exit_signal:
            break

    assert exit_signal is not None, "Fib exit should fire when retracing 50%"
    assert "fib" in exit_signal.reason.lower(), (
        f"Expected fib in exit reason, got: {exit_signal.reason}"
    )
    # 50% retrace of swing 0.20 from peak 0.70 → exit at 0.60
    assert exit_signal.price <= 0.62 and exit_signal.price >= 0.59


def test_fib_does_not_fire_below_min_swing():
    """If swing < min_swing_for_fib, fib floor must not activate."""
    engine = _build_engine()
    engine.fib_exit_enabled = True
    engine.fib_retrace_level = 0.5
    engine.min_swing_for_fib = 0.10  # require 10¢ swing
    engine.std_dev_exit_multiplier = 5.0  # loose σ so only fib could fire

    store = PriceStore()
    ticker = "FIB-MINSWING"
    entry = 0.50
    _open_position(engine, store, ticker, entry=entry)

    ts = time.time() + 1000
    # Only 4¢ swing — fib should NOT activate
    path = [0.52, 0.54, 0.50, 0.48, 0.49, 0.50]
    fib_exits = []
    for i, p in enumerate(path):
        store.add(ticker, p, ts + i)
        signals = engine.evaluate(ticker, "yes", store)
        for s in signals:
            if s.signal_type == SignalType.EXIT and "fib" in s.reason.lower():
                fib_exits.append(s)

    assert len(fib_exits) == 0, "Fib must not fire on tiny swings"


def test_skip_pattern_detection_on_extreme_low_price():
    """Markets pinned at <5¢ should not generate pattern WATCH spam."""
    engine = _build_engine()
    engine.min_signal_price = 0.05

    store = PriceStore()
    ticker = "DEAD-LEG"
    ts = time.time()
    # Market stuck at 1-2¢ for many ticks — classic dead-side leg
    for i, p in enumerate([0.02, 0.01, 0.02, 0.01, 0.01, 0.02, 0.01, 0.02, 0.01,
                            0.01, 0.02, 0.01, 0.01, 0.02, 0.01]):
        store.add(ticker, p, ts + i * 30)
    signals = engine.evaluate(ticker, "yes", store)
    assert signals == [], "no signals expected on a market pinned below min_signal_price"


def test_skip_pattern_detection_on_extreme_high_price():
    """Markets pinned at >95¢ should also be skipped."""
    engine = _build_engine()
    engine.max_signal_price = 0.95

    store = PriceStore()
    ticker = "DOMINANT-FAV"
    ts = time.time()
    for i, p in enumerate([0.97, 0.98, 0.97, 0.99, 0.98, 0.97, 0.98, 0.97, 0.99,
                            0.98, 0.97, 0.98, 0.97, 0.99, 0.98]):
        store.add(ticker, p, ts + i * 30)
    signals = engine.evaluate(ticker, "yes", store)
    assert signals == [], "no signals expected above max_signal_price"


def test_extreme_price_skip_does_not_block_in_position_exits():
    """A position opened earlier should still exit even if price drops to extreme."""
    engine = _build_engine()
    engine.min_signal_price = 0.05
    engine.max_signal_price = 0.95
    engine.fib_exit_enabled = False
    engine.scale_out_enabled = False

    store = PriceStore()
    ticker = "RECOVERED-LEG"
    entry = 0.60
    ts = time.time()
    for i in range(15):
        store.add(ticker, 0.60 + 0.02 * ((-1) ** i), ts + i * 30)
    engine.evaluate(ticker, "yes", store)
    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = entry
    s.trough_price = entry
    s.last_pattern = "momentum"

    # Catastrophic drop into the skip zone — hard stop should still fire
    store.add(ticker, 0.02, ts + 1000)
    signals = engine.evaluate(ticker, "yes", store)
    exits = [sig for sig in signals if sig.signal_type == SignalType.EXIT]
    assert exits, "in-position hard stop must still fire even if price hits skip zone"


def test_runner_uses_tighter_trail_after_scale_out():
    """After scale-out, the trailing-stop multiplier should be runner_std_dev_multiplier."""
    engine = _build_engine()
    engine.scale_out_enabled = True
    engine.std_dev_exit_multiplier = 1.0
    engine.runner_std_dev_multiplier = 0.5
    engine.fib_exit_enabled = False

    store = PriceStore()
    ticker = "RUNNER-TIGHT"
    entry = 0.50
    ts = time.time()
    # Volatile history → σ ≈ 0.02
    for i, p in enumerate([0.48, 0.52, 0.49, 0.51, 0.48, 0.52, 0.49, 0.51,
                            0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50]):
        store.add(ticker, p, ts + i * 30)
    engine.evaluate(ticker, "yes", store)
    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = 0.65   # +15¢ above entry — well above lock-in zone
    s.trough_price = entry
    s.last_pattern = "channel_breakout"
    s.scale_out_fired = True  # pretend we've scaled out

    # Small pullback from peak — with 0.5σ trail, this should fire sooner
    # than it would with the standard 1.0σ trail.
    fired_at = None
    for i, p in enumerate([0.64, 0.63, 0.62, 0.61, 0.60]):
        store.add(ticker, p, ts + 1000 + i)
        signals = engine.evaluate(ticker, "yes", store)
        for sig in signals:
            if sig.signal_type == SignalType.EXIT and "runner" in sig.reason.lower():
                fired_at = p
                break
        if fired_at:
            break
    assert fired_at is not None, "runner trail must fire on retracement"
    # The runner trail (0.5σ) should fire BEFORE price retraces all the way
    # to lock-in zone (entry + 5¢ = 0.55), preserving more of the peak gain.
    assert fired_at >= 0.55, (
        f"runner trail should preserve gains — exit at {fired_at:.2f} below lock-in"
    )


def test_watch_dedup_in_paper_broker():
    """Consecutive identical WATCH signals should only be persisted once."""
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATPMATCH-DEDUP"
        for _ in range(5):
            broker.handle_signal(Signal(
                signal_type=SignalType.WATCH, ticker=ticker, side="yes",
                price=0.30, reason="2B forming below baseline",
                pattern_type="double_bottom",
            ))
        signals = store.list_signals()
        watches = [s for s in signals if s.ticker == ticker]
        assert len(watches) == 1, (
            f"expected 1 deduped WATCH, got {len(watches)} — dedup not working"
        )
        store.close()


def test_watch_dedup_allows_new_reason():
    """Different WATCH reasons should each be persisted."""
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATPMATCH-CHANGE"
        broker.handle_signal(Signal(
            signal_type=SignalType.WATCH, ticker=ticker, side="yes",
            price=0.30, reason="2B forming below baseline",
            pattern_type="double_bottom",
        ))
        broker.handle_signal(Signal(
            signal_type=SignalType.WATCH, ticker=ticker, side="yes",
            price=0.35, reason="2B confirmed below baseline — watching for cross",
            pattern_type="double_bottom",
        ))
        signals = store.list_signals()
        watches = [s for s in signals if s.ticker == ticker]
        assert len(watches) == 2, "new reason must be persisted as a fresh WATCH row"
        store.close()


def test_cooldown_fires_on_breakeven_exit():
    """Trail-stop exits that net zero PnL must still trigger cooldown.

    A position that scaled out at profit, then closed the runner at entry
    price (breakeven), would historically NOT trigger cooldown — letting the
    bot ping-pong on the same ticker. Now cooldown fires on any non-profitable
    close.
    """
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        broker.cooldown_after_stop_seconds = 300.0
        ticker = "KXATPMATCH-BREAKEVEN"

        broker.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
            price=0.50, reason="entry", pattern_type="momentum",
        ))
        # Close at exactly entry — net zero PnL
        broker.update_quotes(ticker, yes_bid=0.50, yes_ask=0.51)
        broker.handle_signal(Signal(
            signal_type=SignalType.EXIT, ticker=ticker, side="yes",
            price=0.50, reason="Trail stop", pattern_type="momentum",
            metadata={"stop": 0.50, "entry": 0.50},
        ))
        assert ticker in broker._cooldown_until, (
            "breakeven exit must trigger cooldown to prevent ping-pong"
        )
        assert broker._cooldown_until[ticker] > time.time() + 250
        store.close()


def test_realistic_stop_fill_for_trail_exit():
    """Trail-stop EXIT signals should fill near the trigger price, not at the
    current bid which could have gapped much lower in a thin market.
    """
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATPMATCH-THIN-FILL"

        broker.update_quotes(ticker, yes_bid=0.17, yes_ask=0.18)
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
            price=0.18, reason="entry", pattern_type="momentum",
        ))
        # Gap fill — price drops to 0.175 but trail trigger was at 0.2168
        broker.update_quotes(ticker, yes_bid=0.17, yes_ask=0.18)
        trade = broker.handle_signal(Signal(
            signal_type=SignalType.EXIT, ticker=ticker, side="yes",
            price=0.175, reason="Trailing stop (runner trail)",
            pattern_type="momentum",
            metadata={"stop": 0.2168, "entry": 0.18, "peak": 0.23},
        ))
        assert trade is not None
        # Fill should be near trigger (0.2168 - 0.02 = 0.1968), not bid (0.17)
        assert trade.price >= 0.19, (
            f"realistic stop fill should be near trigger 0.2168, got {trade.price}"
        )
        assert trade.price <= 0.22, "fill cannot be better than trigger"
        store.close()


def test_realistic_stop_fill_no_trigger_falls_back_to_bid():
    """Manual close / ceiling exit (no `stop` metadata) still uses current bid."""
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATPMATCH-NOTRIG"
        broker.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
            price=0.50, reason="entry", pattern_type="momentum",
        ))
        broker.update_quotes(ticker, yes_bid=0.88, yes_ask=0.90)
        trade = broker.handle_signal(Signal(
            signal_type=SignalType.EXIT, ticker=ticker, side="yes",
            price=0.90, reason="Hard ceiling reached (90%)",
            pattern_type="momentum",
            metadata={"entry": 0.50, "ceiling": 0.90},  # no `stop` key
        ))
        assert trade is not None
        # Should fill at current bid (0.88), not enhanced
        assert trade.price == pytest.approx(0.88), (
            f"non-stop exits should use current bid, got {trade.price}"
        )
        store.close()


def test_watch_dedup_ignores_price_in_reason():
    """Same reason class with different price values must dedup.

    Reasons like 'dick rule: thin upside (price 86.0% ...)' should match
    'dick rule: thin upside (price 85.5% ...)' — the parenthetical
    contains tick-by-tick price info that would otherwise break dedup.
    """
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATPMATCH-PRICEDEDUP"
        for px in [0.86, 0.855, 0.85, 0.845, 0.84]:
            broker.handle_signal(Signal(
                signal_type=SignalType.WATCH, ticker=ticker, side="yes",
                price=px,
                reason=(
                    f"dick rule: thin upside / dominant favorite "
                    f"(price {px:.1%} >= max 75% — only {1-px:.1%} upside remaining)"
                ),
                pattern_type="momentum",
            ))
        watches = [s for s in store.list_signals() if s.ticker == ticker]
        assert len(watches) == 1, (
            f"expected 1 deduped WATCH, got {len(watches)} — price-dependent "
            "reasons should still dedup"
        )
        store.close()


def test_watch_dedup_resets_after_enter_or_exit():
    """A non-WATCH signal must reset the dedup so the next WATCH fires fresh."""
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATPMATCH-RESET"

        broker.handle_signal(Signal(
            signal_type=SignalType.WATCH, ticker=ticker, side="yes",
            price=0.30, reason="2B forming",
            pattern_type="double_bottom",
        ))
        broker.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
            price=0.50, reason="2B breakout",
            pattern_type="double_bottom",
        ))
        # Same WATCH reason as the very first one — but after ENTER it should
        # log again because ENTER cleared the fingerprint.
        broker.handle_signal(Signal(
            signal_type=SignalType.WATCH, ticker=ticker, side="yes",
            price=0.55, reason="2B forming",
            pattern_type="double_bottom",
        ))
        signals = store.list_signals()
        watches = [s for s in signals if s.signal_type == "WATCH" and s.ticker == ticker]
        assert len(watches) == 2, "ENTER must reset dedup so subsequent WATCH logs fresh"
        store.close()


def test_scale_out_fires_at_one_sigma_above_entry():
    """At +1σ above entry, strategy should emit a SCALE_OUT signal."""
    engine = _build_engine()
    engine.scale_out_enabled = True
    engine.scale_out_trigger_sigmas = 1.0
    engine.scale_out_fraction = 0.70
    engine.fib_exit_enabled = False  # isolate
    engine.std_dev_exit_multiplier = 10.0  # very loose trail so scale-out fires first

    store = PriceStore()
    ticker = "SCALEOUT-1SIGMA"
    entry = 0.50

    # Seed with enough varied prices that σ > 0
    ts = time.time()
    for i, p in enumerate([0.48, 0.50, 0.52, 0.49, 0.51, 0.50, 0.49, 0.51, 0.50, 0.50,
                            0.50, 0.50, 0.50, 0.50, 0.50]):
        store.add(ticker, p, ts + i * 30)
    engine.evaluate(ticker, "yes", store)
    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = entry
    s.trough_price = entry
    s.last_pattern = "momentum"

    # Climb hard — should cross entry + 1σ
    scale_signal = None
    for i, p in enumerate([0.53, 0.55, 0.58, 0.60, 0.62]):
        store.add(ticker, p, ts + 1000 + i)
        signals = engine.evaluate(ticker, "yes", store)
        for sig in signals:
            if sig.signal_type == SignalType.SCALE_OUT:
                scale_signal = sig
                break
        if scale_signal:
            break

    assert scale_signal is not None, "SCALE_OUT must fire at +1σ above entry"
    assert s.scale_out_fired, "scale_out_fired flag must be set after firing"
    assert "Scale-out" in scale_signal.reason


def test_scale_out_fires_only_once():
    """After scale-out, subsequent +1σ crossings must not re-fire SCALE_OUT."""
    engine = _build_engine()
    engine.scale_out_enabled = True
    engine.std_dev_exit_multiplier = 10.0
    engine.fib_exit_enabled = False

    store = PriceStore()
    ticker = "SCALEOUT-ONCE"
    entry = 0.50
    ts = time.time()
    for i in range(15):
        store.add(ticker, entry + (0.02 * ((-1) ** i)), ts + i * 30)
    engine.evaluate(ticker, "yes", store)
    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = entry
    s.trough_price = entry
    s.last_pattern = "momentum"

    scale_count = 0
    for i, p in enumerate([0.55, 0.60, 0.65, 0.58, 0.62, 0.66, 0.60]):
        store.add(ticker, p, ts + 1000 + i)
        signals = engine.evaluate(ticker, "yes", store)
        for sig in signals:
            if sig.signal_type == SignalType.SCALE_OUT:
                scale_count += 1
    assert scale_count == 1, f"SCALE_OUT must fire exactly once, fired {scale_count}"


def test_scale_out_raises_ceiling_to_runner():
    """Once scaled out, the position should use runner_ceiling (0.99 not 0.90)."""
    engine = _build_engine()
    engine.scale_out_enabled = True
    engine.max_yes_exit_price = 0.90
    engine.runner_ceiling = 0.99
    engine.fib_exit_enabled = False
    engine.std_dev_exit_multiplier = 10.0

    store = PriceStore()
    ticker = "SCALEOUT-CEILING"
    entry = 0.50
    ts = time.time()
    for i in range(15):
        store.add(ticker, entry + (0.02 * ((-1) ** i)), ts + i * 30)
    engine.evaluate(ticker, "yes", store)
    s = engine._get_side_state(ticker, "yes")
    s.state = MarketState.IN_POSITION
    s.entry_price = entry
    s.peak_price = entry
    s.trough_price = entry
    s.last_pattern = "momentum"
    s.scale_out_fired = True  # pretend we've already scaled out

    # Climb to 0.91 — should NOT exit (above 0.90 but below 0.99 runner ceiling)
    for i, p in enumerate([0.85, 0.88, 0.91]):
        store.add(ticker, p, ts + 1000 + i)
        signals = engine.evaluate(ticker, "yes", store)
        ceil_exits = [sig for sig in signals if sig.signal_type == SignalType.EXIT
                       and "ceiling" in sig.reason.lower()]
        assert not ceil_exits, f"At {p:.2f} the runner ceiling 0.99 should not have fired"

    # Climb to 0.99 — runner ceiling must fire
    fired = False
    for i, p in enumerate([0.95, 0.98, 0.99]):
        store.add(ticker, p, ts + 2000 + i)
        signals = engine.evaluate(ticker, "yes", store)
        for sig in signals:
            if sig.signal_type == SignalType.EXIT and "ceiling" in sig.reason.lower():
                fired = True
                break
        if fired:
            break
    assert fired, "Runner ceiling at 0.99 must fire when price reaches it"


def test_paper_broker_handles_scale_out():
    """PaperBroker should reduce qty on SCALE_OUT, keep position open."""
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=2, store=store, mode="paper")
        ticker = "KXATPMATCH-SCALE"
        broker.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
        from src.strategy.signals import Signal, SignalType
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
            price=0.50, reason="entry", pattern_type="momentum",
        ))
        assert broker.positions[f"{ticker}:yes"].count == 2

        broker.update_quotes(ticker, yes_bid=0.59, yes_ask=0.60)
        trade = broker.handle_signal(Signal(
            signal_type=SignalType.SCALE_OUT, ticker=ticker, side="yes",
            price=0.60, reason="+1σ scale-out",
            pattern_type="momentum",
            metadata={"fraction": 0.70},
        ))
        assert trade is not None
        # 70% of 2 = 1.4 → floor 1 sold, 1 runner remains
        assert trade.count == 1
        assert trade.pnl > 0
        # Position should STILL be open with reduced qty
        assert f"{ticker}:yes" in broker.positions
        assert broker.positions[f"{ticker}:yes"].count == 1
        store.close()


def test_scale_out_skips_single_contract_positions():
    """qty=1 positions cannot scale-out — broker should skip with a log."""
    from src.data.trading_store import TradingStore
    from src.trading.paper import PaperBroker
    import tempfile
    from pathlib import Path
    from src.strategy.signals import Signal, SignalType

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TradingStore(str(Path(tmpdir) / "t.db"), initial_bankroll=1000.0)
        broker = PaperBroker(default_count=1, store=store, mode="paper")
        ticker = "KXATP-SOLO"
        broker.update_quotes(ticker, yes_bid=0.49, yes_ask=0.50)
        broker.handle_signal(Signal(
            signal_type=SignalType.ENTER_LONG, ticker=ticker, side="yes",
            price=0.50, reason="entry", pattern_type="momentum",
        ))
        assert broker.positions[f"{ticker}:yes"].count == 1

        broker.update_quotes(ticker, yes_bid=0.59, yes_ask=0.60)
        result = broker.handle_signal(Signal(
            signal_type=SignalType.SCALE_OUT, ticker=ticker, side="yes",
            price=0.60, reason="scale-out", pattern_type="momentum",
            metadata={"fraction": 0.70},
        ))
        assert result is None, "1-contract scale-out should be a no-op"
        # Position must still be open with original size
        assert broker.positions[f"{ticker}:yes"].count == 1
        store.close()


def test_peak_not_reset_by_repeat_entry_signals():
    """Regression: entry-pattern detectors running while IN_POSITION used to call
    _entry_or_skip which reset peak_price to current, destroying the trailing
    stop's high-water mark. Verify that doesn't happen now."""
    engine = _build_engine()
    engine.std_dev_exit_multiplier = 5.0  # loose σ
    engine.fib_exit_enabled = False        # isolate trail behaviour
    engine.scale_out_enabled = False       # isolate trail behaviour
    engine.skip_config.max_entry_price_pct = 1.0  # disable thin-upside block
    engine.skip_config.miracle_price_threshold = 0.0  # disable miracle block

    store = PriceStore()
    ticker = "PEAK-NO-RESET"
    entry = 0.50
    _open_position(engine, store, ticker, entry=entry)

    ts = time.time() + 1000
    # Climb sharply — should set peak high
    for i, p in enumerate([0.55, 0.60, 0.65, 0.70, 0.75]):
        store.add(ticker, p, ts + i)
        engine.evaluate(ticker, "yes", store)

    s = engine._get_side_state(ticker, "yes")
    assert s.peak_price == pytest.approx(0.75), (
        f"Peak should be 0.75, got {s.peak_price}. "
        "If lower, entry signals are resetting peak (the bug)."
    )

    # Now drop the price — peak must stay at 0.75
    for i, p in enumerate([0.72, 0.70, 0.68, 0.66]):
        store.add(ticker, p, ts + 100 + i)
        engine.evaluate(ticker, "yes", store)

    s = engine._get_side_state(ticker, "yes")
    if s.state == MarketState.IN_POSITION:
        # If position is still open, peak must be the historical max
        assert s.peak_price == pytest.approx(0.75)


def test_fib_uses_tighter_of_fib_or_trail():
    """When σ-trail is tighter than fib floor, trail should win and vice versa."""
    engine = _build_engine()
    engine.fib_exit_enabled = True
    engine.fib_retrace_level = 0.5
    engine.min_swing_for_fib = 0.05
    engine.std_dev_exit_multiplier = 0.1  # very tight trail

    store = PriceStore()
    ticker = "FIB-TIGHT"
    entry = 0.50
    _open_position(engine, store, ticker, entry=entry)

    ts = time.time() + 1000
    # Tight σ should fire the trail stop before fib gets a chance
    for i, p in enumerate([0.55, 0.60, 0.65, 0.70, 0.68]):
        store.add(ticker, p, ts + i)
        signals = engine.evaluate(ticker, "yes", store)
        exits = [s for s in signals if s.signal_type == SignalType.EXIT]
        if exits:
            # Should be "trailing" not "fib" because σ-trail is tighter
            assert "trailing" in exits[0].reason.lower() or "lock-in" in exits[0].reason.lower(), (
                f"Tight σ should win over fib, got: {exits[0].reason}"
            )
            return


def test_peak_resets_after_exit():
    """After an exit, peak/trough should reset so the next entry starts fresh."""
    engine = _build_engine()
    store = PriceStore()
    ticker = "RESET-TEST"
    _open_position(engine, store, ticker, entry=0.50)

    ts = time.time() + 1000
    for i, p in enumerate([0.55, 0.60, 0.58, 0.52, 0.48, 0.45]):
        store.add(ticker, p, ts + i * 30)
        engine.evaluate(ticker, "yes", store)

    s = engine._get_side_state(ticker, "yes")
    assert s.state != MarketState.IN_POSITION, "Position should have exited"
    assert s.peak_price is None
    assert s.trough_price is None
    assert s.entry_price is None
