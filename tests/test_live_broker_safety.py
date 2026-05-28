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


class FakeClient:
    def __init__(self):
        self.orders = []
        self.market_positions = []

    def get_balance(self):
        return {"balance": 1700}

    def get_positions(self, ticker=None):
        if ticker:
            return {"market_positions": [p for p in self.market_positions if p.get("ticker") == ticker]}
        return {"market_positions": list(self.market_positions)}

    def get_market(self, ticker):
        return {"market": {"ticker": ticker, "yes_bid_dollars": 0.48, "yes_ask_dollars": 0.50}}

    def create_order(self, **kwargs):
        order = {"order_id": f"o{len(self.orders)+1}", **kwargs}
        self.orders.append(order)
        # Simulate immediate fill by mutating local positions.
        ticker = kwargs["ticker"]
        side = kwargs["side"]
        action = kwargs["action"]
        count = int(kwargs["count"])
        pos = next((p for p in self.market_positions if p["ticker"] == ticker), None)
        if pos is None:
            pos = {"ticker": ticker, "yes_count_fp": 0, "no_count_fp": 0, "yes_price": 0.5}
            self.market_positions.append(pos)
        key = f"{side}_count_fp"
        if action == "buy":
            pos[key] = int(pos.get(key, 0)) + count
        else:
            pos[key] = max(0, int(pos.get(key, 0)) - count)
        return {"order": order}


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


def test_exit_allowed_even_when_entry_safety_blocked(tmp_path):
    store = TradingStore(str(tmp_path / "live3.db"), initial_bankroll=17.0)
    client = FakeClient()
    client.market_positions = [{"ticker": "KXTEST-1", "yes_count_fp": 1, "no_count_fp": 0, "yes_price": 0.52}]
    broker = LiveBroker(
        client=client,
        live_enabled=True,
        dry_run=False,
        store=store,
        session_start_hour_utc=(time.gmtime().tm_hour + 1) % 24,
        session_end_hour_utc=(time.gmtime().tm_hour + 2) % 24,
    )
    sig = Signal(SignalType.EXIT, "KXTEST-1", "yes", 0.50, "manual")
    broker.handle_signal(sig)
    assert any(o.get("action") == "sell" for o in client.orders)
    store.close()


def test_duplicate_live_entry_blocked(tmp_path):
    store = TradingStore(str(tmp_path / "live4.db"), initial_bankroll=17.0)
    risk = RiskManager(
        bankroll_usd=17.0,
        min_cash_reserve_usd=5.0,
        min_balance_to_trade_usd=12.0,
        max_total_exposure_usd=10.0,
        max_contracts_per_order=1,
    )
    client = FakeClient()
    broker = LiveBroker(
        client=client,
        live_enabled=True,
        dry_run=False,
        store=store,
        risk=risk,
        session_start_hour_utc=0,
        session_end_hour_utc=24,
    )
    sig = Signal(SignalType.ENTER_LONG, "KXTEST-2", "yes", 0.5, "test", "momentum")
    broker.handle_signal(sig)
    broker.handle_signal(sig)
    buys = [o for o in client.orders if o.get("action") == "buy"]
    assert len(buys) == 1
    store.close()
