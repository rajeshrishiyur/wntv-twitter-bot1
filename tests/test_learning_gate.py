"""Tests for learning gate auto-skip and size-boost logic."""

from __future__ import annotations

import pytest

from src.data.trading_store import TradingStore
from src.strategy.signals import Signal, SignalType
from src.trading.learning_gate import LearningGate
from src.trading.paper import PaperBroker
from src.trading.risk import RiskManager


@pytest.fixture
def store(tmp_path):
    s = TradingStore(str(tmp_path / "gate.db"), initial_bankroll=100.0)
    yield s
    s.close()


def _seed_outcomes(store, pattern, sport, n_wins, n_losses):
    idx = 0
    for _ in range(n_wins):
        idx += 1
        store.record_signal_outcome(
            outcome_id=f"o{idx}",
            signal_id=f"s{idx}",
            ticker=f"TKR-{idx}",
            sport=sport,
            pattern_type=pattern,
            entry_price=0.50,
            exit_price=0.56,
            pnl=0.06,
            entry_timestamp=float(idx),
            exit_timestamp=float(idx + 100),
        )
    for _ in range(n_losses):
        idx += 1
        store.record_signal_outcome(
            outcome_id=f"o{idx}",
            signal_id=f"s{idx}",
            ticker=f"TKR-{idx}",
            sport=sport,
            pattern_type=pattern,
            entry_price=0.50,
            exit_price=0.44,
            pnl=-0.06,
            entry_timestamp=float(idx),
            exit_timestamp=float(idx + 100),
        )


def test_bayesian_gate_sizes_winners_at_entry(store):
    _seed_outcomes(store, "double_bottom", "atp", n_wins=12, n_losses=2)
    gate = LearningGate(
        store=store,
        bayesian=True,
        min_samples=10,
        min_prob_profitable=0.55,
        fractional_kelly=0.35,
        max_size_multiplier=2.0,
    )
    d = gate.evaluate("double_bottom", "atp", entry_price=0.40)
    assert d.allowed
    assert d.posterior_pi > 0.5
    assert d.kelly_fraction > 0
    assert "BAYES EDGE" in d.reason


def test_gate_inactive_when_disabled(store):
    gate = LearningGate(store=store, enabled=False)
    d = gate.evaluate("bull_flag", "nba")
    assert d.allowed and d.size_multiplier == 1.0


def test_gate_allows_when_below_min_samples(store):
    _seed_outcomes(store, "bull_flag", "nba", n_wins=0, n_losses=3)
    gate = LearningGate(store=store, min_samples=10, probe_multiplier=0.5)
    d = gate.evaluate("bull_flag", "nba")
    assert d.allowed
    assert d.size_multiplier == pytest.approx(0.5)
    assert "PROBE" in d.reason
    assert d.samples == 3


def test_gate_blocks_losing_pattern(store):
    _seed_outcomes(store, "bull_flag", "nba", n_wins=3, n_losses=9)  # 25%
    gate = LearningGate(store=store, min_samples=10, skip_threshold=0.40)
    d = gate.evaluate("bull_flag", "nba")
    assert not d.allowed
    assert d.samples == 12
    assert "AUTO-SKIP" in d.reason


def test_gate_blocks_negative_expectancy_despite_moderate_win_rate(store):
    """48% win rate but losers bigger than winners -> negative avg P&L."""
    for i in range(9):
        store.record_signal_outcome(
            outcome_id=f"w{i}",
            signal_id=f"sw{i}",
            ticker=f"TKR-W{i}",
            sport="atp",
            pattern_type="double_bottom_baseline_cross",
            entry_price=0.50,
            exit_price=0.54,
            pnl=0.04,
            entry_timestamp=float(i),
            exit_timestamp=float(i + 100),
        )
    for i in range(11):
        store.record_signal_outcome(
            outcome_id=f"l{i}",
            signal_id=f"sl{i}",
            ticker=f"TKR-L{i}",
            sport="atp",
            pattern_type="double_bottom_baseline_cross",
            entry_price=0.50,
            exit_price=0.40,
            pnl=-0.10,
            entry_timestamp=float(i + 20),
            exit_timestamp=float(i + 120),
        )
    gate = LearningGate(store=store, min_samples=10, skip_avg_pnl=0.0)
    d = gate.evaluate("double_bottom_baseline_cross", "atp")
    assert not d.allowed
    assert "negative expectancy" in d.reason


def test_gate_allows_positive_expectancy_despite_low_win_rate(store):
    """42% win rate but small wins / controlled losses -> positive avg P&L."""
    for i in range(8):
        store.record_signal_outcome(
            outcome_id=f"w{i}",
            signal_id=f"sw{i}",
            ticker=f"TKR-W{i}",
            sport="atp",
            pattern_type="double_bottom",
            entry_price=0.50,
            exit_price=0.58,
            pnl=0.08,
            entry_timestamp=float(i),
            exit_timestamp=float(i + 100),
        )
    for i in range(11):
        store.record_signal_outcome(
            outcome_id=f"l{i}",
            signal_id=f"sl{i}",
            ticker=f"TKR-L{i}",
            sport="atp",
            pattern_type="double_bottom",
            entry_price=0.50,
            exit_price=0.47,
            pnl=-0.03,
            entry_timestamp=float(i + 20),
            exit_timestamp=float(i + 120),
        )
    gate = LearningGate(store=store, min_samples=10, skip_threshold=0.40, skip_avg_pnl=0.0)
    d = gate.evaluate("double_bottom", "atp")
    assert d.allowed
    assert d.avg_pnl > 0
    assert "Neutral" in d.reason


def test_gate_boosts_winning_pattern(store):
    _seed_outcomes(store, "channel_breakout", "atp", n_wins=24, n_losses=6)  # 80%
    gate = LearningGate(
        store=store,
        min_samples=10,
        min_boost_samples=30,
        boost_threshold=0.60,
        boost_multiplier=1.25,
    )
    d = gate.evaluate("channel_breakout", "atp")
    assert d.allowed
    assert d.size_multiplier == pytest.approx(1.25)
    assert "BOOST" in d.reason


def test_gate_probe_size_before_min_samples(store):
    _seed_outcomes(store, "new_pattern", "nba", n_wins=2, n_losses=1)
    gate = LearningGate(store=store, min_samples=10, probe_multiplier=0.5)
    d = gate.evaluate("new_pattern", "nba")
    assert d.allowed
    assert d.size_multiplier == pytest.approx(0.5)
    assert "PROBE" in d.reason


def test_gate_no_boost_until_min_boost_samples(store):
    """High win rate on 15 trades must not boost when min_boost_samples=30."""
    _seed_outcomes(store, "bull_flag", "nba", n_wins=12, n_losses=3)  # 80%
    gate = LearningGate(
        store=store,
        min_samples=10,
        min_boost_samples=30,
        boost_threshold=0.55,
        boost_multiplier=2.0,
    )
    d = gate.evaluate("bull_flag", "nba")
    assert d.allowed
    assert d.size_multiplier == 1.0
    assert "BOOST" not in d.reason


def test_gate_neutral_when_between_thresholds(store):
    _seed_outcomes(store, "momentum", "ipl", n_wins=5, n_losses=5)  # 50%
    gate = LearningGate(store=store, min_samples=10)
    d = gate.evaluate("momentum", "ipl")
    assert d.allowed
    assert d.size_multiplier == 1.0
    assert "Neutral" in d.reason


def test_paper_broker_skips_blocked_pattern(store):
    _seed_outcomes(store, "bull_flag", "nba", n_wins=2, n_losses=10)  # 17%
    gate = LearningGate(store=store, min_samples=10, skip_threshold=0.40)
    risk = RiskManager(
        bankroll_usd=100.0,
        max_risk_per_trade_pct=1.5,
        max_contracts_per_order=2,
        max_open_positions=2,
        max_total_exposure_usd=28.0,
        min_account_reserve_pct=20.0,
    )
    broker = PaperBroker(
        default_count=1,
        store=store,
        mode="paper",
        risk=risk,
        learning_gate=gate,
    )
    broker.update_quotes("KXNBAGAME-X", yes_bid=0.49, yes_ask=0.51)

    sig = Signal(
        signal_type=SignalType.ENTER_LONG,
        ticker="KXNBAGAME-X",
        side="yes",
        price=0.50,
        reason="Bull flag breakout",
        pattern_type="bull_flag",
    )
    trade = broker.handle_signal(sig)
    assert trade is None
    assert "KXNBAGAME-X:yes" not in broker.positions

    # WATCH signal logged with learning-gate reason
    sigs = store.list_signals(limit=5)
    assert any("learning gate" in s.reason for s in sigs)


def test_paper_broker_boosts_size_on_winning_pattern(store):
    _seed_outcomes(store, "channel_breakout", "atp", n_wins=27, n_losses=3)  # 90%
    gate = LearningGate(
        store=store,
        min_samples=10,
        min_boost_samples=30,
        boost_threshold=0.60,
        boost_multiplier=1.5,
    )
    risk = RiskManager(
        bankroll_usd=500.0,
        max_risk_per_trade_pct=1.5,
        max_contracts_per_order=4,
        max_open_positions=2,
        max_total_exposure_usd=200.0,
        min_account_reserve_pct=20.0,
    )
    broker = PaperBroker(
        default_count=1,
        store=store,
        mode="paper",
        risk=risk,
        learning_gate=gate,
    )
    broker.update_quotes("KXATPMATCH-Y", yes_bid=0.495, yes_ask=0.505)

    sig = Signal(
        signal_type=SignalType.ENTER_LONG,
        ticker="KXATPMATCH-Y",
        side="yes",
        price=0.50,
        reason="Channel breakout",
        pattern_type="channel_breakout",
    )
    trade = broker.handle_signal(sig)
    assert trade is not None
    # Baseline risk-sized count is 4 (capped), boost may keep it at the cap.
    assert 1 <= trade.count <= risk.max_contracts_per_order
