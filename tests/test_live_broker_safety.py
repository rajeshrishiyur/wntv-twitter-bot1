import time

from src.data.trading_store import TradingStore
from src.strategy.signals import Signal, SignalType
from src.trading.live import LiveBroker
from src.trading.risk import RiskManager


class FailingClient:
    def get_balance(self):
        raise RuntimeError("balance failed")

    def get_positions(self, ticker=None):
        raise RuntimeError("positions failed")

    def get_market(self, ticker):
        raise RuntimeError("market failed")

    def create_order(self, **kwargs):
        raise RuntimeError("order failed")


def test_live_broker_halts_after_repeated_api_failures(tmp_path):
    store = TradingStore(str(tmp_path / "live.db"), initial_bankroll=17.0)
    risk = RiskManager(
        bankroll_usd=17.0,
        min_cash_reserve_usd=5.0,
        min_balance_to_trade_usd=12.0,
        max_daily_loss_usd=4.0,
    )
    broker = LiveBroker(
        client=FailingClient(),
        live_enabled=True,
        dry_run=True,
        store=store,
        risk=risk,
        max_api_failures_before_halt=2,
        session_start_hour_utc=0,
        session_end_hour_utc=24,
    )
    sig = Signal(SignalType.ENTER_LONG, "KXTEST-1", "yes", 0.45, "test", "momentum")
    broker.handle_signal(sig)
    broker.handle_signal(sig)
    status = broker.get_status()
    assert status["safety_halted"] is True
    assert "API failures" in status["safety_reason"]
    store.close()


def test_live_broker_respects_session_window(tmp_path):
    store = TradingStore(str(tmp_path / "live2.db"), initial_bankroll=17.0)
    broker = LiveBroker(
        client=FailingClient(),
        live_enabled=True,
        dry_run=True,
        store=store,
        session_start_hour_utc=(time.gmtime().tm_hour + 1) % 24,
        session_end_hour_utc=(time.gmtime().tm_hour + 2) % 24,
    )
    assert broker._check_safety() is False
    store.close()
