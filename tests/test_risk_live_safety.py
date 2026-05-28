from src.strategy.signals import Signal, SignalType
from src.trading.risk import RiskManager


def test_risk_halts_at_cash_floor():
    r = RiskManager(
        bankroll_usd=11.5,
        min_cash_reserve_usd=12.0,
        min_balance_to_trade_usd=12.0,
        max_daily_loss_usd=5.0,
    )
    d = r.check_entry(
        Signal(SignalType.ENTER_LONG, "KXTEST-1", "yes", 0.5, "x"),
        fill_price=0.5,
        open_positions=[],
    )
    assert not d.allowed
    assert "Capital floor" in d.reason or "Balance too low" in d.reason


def test_low_equity_caps_to_one_contract():
    r = RiskManager(
        bankroll_usd=17.0,
        max_risk_per_trade_pct=20.0,
        low_equity_max_risk_pct=3.0,
        low_equity_cutoff_usd=20.0,
        min_cash_reserve_usd=5.0,
        min_account_reserve_pct=20.0,
        max_total_exposure_usd=20.0,
        max_contracts_per_order=10,
    )
    d = r.size_order(entry_price=0.2, open_positions=[])
    assert d.allowed
    assert d.count == 1


def test_market_quality_blocks_wide_spread():
    r = RiskManager(max_spread_pct=0.05)
    q = r.check_market_quality(yes_bid=0.40, yes_ask=0.50)
    assert not q.allowed
    assert "Spread" in q.reason
