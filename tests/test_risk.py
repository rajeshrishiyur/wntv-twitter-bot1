"""Tests for risk manager."""

from __future__ import annotations

from src.trading.risk import RiskManager
from src.strategy.signals import Signal, SignalType


def test_position_size_capped_by_bankroll_pct():
    risk = RiskManager(bankroll_usd=100.0, max_risk_per_trade_pct=2.0, max_contracts_per_order=100)
    # 2% of $100 usable (80 after 20% reserve) = $1.60 risk budget / $0.50 = 3 contracts
    decision = risk.size_order(entry_price=0.50, open_positions=[])
    assert decision.allowed
    assert decision.count == 3


def test_blocks_when_max_open_positions():
    risk = RiskManager(max_open_positions=2)
    open_pos = [{"entry_price": 0.5, "count": 1}, {"entry_price": 0.6, "count": 1}]
    decision = risk.size_order(0.50, open_pos)
    assert not decision.allowed


def test_entry_slippage_guard():
    risk = RiskManager(bankroll_usd=1000, max_entry_slippage_pct=0.02)
    signal = Signal(
        signal_type=SignalType.ENTER_LONG,
        ticker="T",
        side="yes",
        price=0.50,
        reason="test",
    )
    decision = risk.check_entry(signal, fill_price=0.55, open_positions=[])
    assert not decision.allowed


def test_hard_stop_triggers():
    risk = RiskManager(stop_loss_pct=0.08)
    assert risk.check_hard_stop(0.50, 0.45, "yes") is True
    assert risk.check_hard_stop(0.50, 0.47, "yes") is False
