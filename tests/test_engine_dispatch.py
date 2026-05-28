"""Engine routing: totals markets -> System2; moneyline markets -> System1.

These tests exercise the dispatch logic in
:meth:`TradingEngine._process_market` without spinning up a real Kalshi
client, broker, or HTTP listener.
"""

from __future__ import annotations

import pytest

from src.data.nba_live import GAME_STATUS_HALFTIME, NBAGameState
from src.markets.scanner import QualifiedMarket
from src.strategy.signals import Signal, SignalType


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    """Return a TradingEngine wired against fake clients/strategies.

    We patch out the network-touching pieces (KalshiClient, broker, scanner
    poll) so we can inspect the dispatch path directly. The strategies are
    replaced with stubs that record every call.
    """
    from src.trading.engine import TradingEngine

    class StubKalshi:
        def get_markets(self, **_kw):
            return {"markets": []}

    class StubBroker:
        def __init__(self):
            self.last_entry_rejected = None
            self.signals = []

        def handle_signal(self, signal):
            self.signals.append(signal)

        def get_status(self):
            return {"realized_pnl": 0.0}

    class StubSystem1:
        def __init__(self):
            self.calls = []
            self._side_states: dict = {}

        def evaluate(self, *, ticker, side, price_store, market_title=""):
            self.calls.append(ticker)
            return []

        def reject_entry(self, ticker, side):
            self.calls.append(("reject", ticker, side))

        def _state_key(self, ticker, side):
            return f"{ticker}:{side}"

    class StubSystem2:
        def __init__(self):
            self.calls = []
            self.min_edge = 0.04
            self.sigma_per_min = 1.6
            self.enable_after_halftime_only = True

        def evaluate(self, *, market, game_state, ladder_strikes=None):
            self.calls.append(market.ticker)
            # Emit one canned signal to confirm broker dispatch happens.
            return [
                Signal(
                    signal_type=SignalType.ENTER_LONG,
                    ticker=market.ticker,
                    side="yes",
                    price=market.yes_ask,
                    reason="stub",
                    pattern_type="totals_fair_value",
                    metadata={},
                )
            ]

        def reject_entry(self, ticker, side):
            self.calls.append(("reject", ticker, side))

    class StubNBALive:
        def __init__(self, gs):
            self.gs = gs

        def get_state_for(self, _evt):
            return self.gs

        def cache_age_seconds(self):
            return 0.5

        def current_source(self):
            return "cdn.nba.com"

    # Build a minimal config that doesn't trigger real construction inside __init__
    cfg = {
        "trading": {"initial_bankroll": 1000.0, "poll_interval_seconds": 1},
        "data": {
            "sqlite_path": str(tmp_path / "p.db"),
            "trading_db_path": str(tmp_path / "t.db"),
        },
        "markets": {
            "sports": ["nba"],
            "min_volume_dollars": 0,
            "bot_series": {"nba": ["KXNBAGAME", "KXNBATOTAL"]},
        },
        "strategy": {
            "system1": {},
            "system2_totals": {"enabled": True},
        },
        "patterns": {},
        "risk": {},
        "skip_filters": {},
        "learning": {"enabled": False},
        "kalshi_api": {},
        "kalshi": {"env": "demo"},
    }

    engine = TradingEngine(client=StubKalshi(), config=cfg, mode="alerts")
    # Replace strategies + broker + nba_live with stubs.
    engine.strategy = StubSystem1()
    engine.totals_strategy = StubSystem2()
    engine.broker = StubBroker()
    halftime_gs = NBAGameState(
        game_id="g",
        home_tricode="CLE",
        away_tricode="NYK",
        home_score=55,
        away_score=50,
        period=2,
        clock_seconds_remaining=0.0,
        seconds_elapsed_total=1440.0,
        seconds_remaining_total=1440.0,
        status=GAME_STATUS_HALFTIME,
        source="cdn.nba.com",
    )
    engine.nba_live = StubNBALive(halftime_gs)
    return engine


def _moneyline(ticker: str = "KXNBAGAME-26MAY25NYKCLE-NYK") -> QualifiedMarket:
    return QualifiedMarket(
        ticker=ticker, title="Knicks", event_ticker="KXNBAGAME-26MAY25NYKCLE",
        series_ticker="KXNBAGAME", sport="nba",
        volume_dollars=1_000_000, yes_bid=0.4, yes_ask=0.5, last_price=0.45,
        status="active", raw={}, market_type="moneyline", totals_strike=None,
    )


def _totals(strike: float = 213.0) -> QualifiedMarket:
    return QualifiedMarket(
        ticker=f"KXNBATOTAL-26MAY25NYKCLE-{int(strike)}",
        title=f"Totals bucket {int(strike)}",
        event_ticker="KXNBATOTAL-26MAY25NYKCLE",
        series_ticker="KXNBATOTAL", sport="nba",
        volume_dollars=1_500_000, yes_bid=0.08, yes_ask=0.10, last_price=0.09,
        status="active", raw={},
        market_type="totals", totals_strike=strike,
    )


def test_moneyline_routes_to_system1(fake_engine):
    fake_engine.active_markets = [_moneyline()]
    fake_engine._process_market(_moneyline())
    assert fake_engine.strategy.calls == ["KXNBAGAME-26MAY25NYKCLE-NYK"]
    assert fake_engine.totals_strategy.calls == []


def test_totals_routes_to_system2(fake_engine):
    market = _totals(213)
    fake_engine.active_markets = [market]
    fake_engine._process_market(market)
    assert fake_engine.totals_strategy.calls == [market.ticker]
    # System1 should not be invoked for totals
    assert market.ticker not in fake_engine.strategy.calls


def test_totals_signal_reaches_broker(fake_engine):
    market = _totals(213)
    fake_engine.active_markets = [market]
    fake_engine._process_market(market)
    assert len(fake_engine.broker.signals) == 1
    sig = fake_engine.broker.signals[0]
    assert sig.signal_type == SignalType.ENTER_LONG
    assert sig.ticker == market.ticker
    assert sig.pattern_type == "totals_fair_value"


def test_totals_with_no_game_state_emits_nothing(fake_engine):
    """When NBALiveClient has no matching game (e.g. no live games tonight)."""
    class NullNBALive:
        def get_state_for(self, _evt):
            return None

        def cache_age_seconds(self):
            return None

        def current_source(self):
            return None

    fake_engine.nba_live = NullNBALive()
    market = _totals(213)
    fake_engine.active_markets = [market]
    fake_engine._process_market(market)
    assert fake_engine.totals_strategy.calls == []
    assert fake_engine.broker.signals == []


def test_ladder_strikes_collected_from_active_markets(fake_engine):
    """The engine should pass *all* totals strikes for the same event."""
    captured: list = []

    class CapturingSystem2:
        min_edge = 0.04
        sigma_per_min = 1.6
        enable_after_halftime_only = True

        def evaluate(self, *, market, game_state, ladder_strikes=None):
            captured.append(list(ladder_strikes or []))
            return []

        def reject_entry(self, *_args):
            pass

    fake_engine.totals_strategy = CapturingSystem2()
    a = _totals(210)
    b = _totals(213)
    c = _totals(216)
    fake_engine.active_markets = [a, b, c]
    fake_engine._process_market(b)
    assert captured == [[210.0, 213.0, 216.0]]


def test_reject_entry_routes_to_correct_strategy(fake_engine):
    """When the broker rejects an entry on a totals market, only System2's
    reject_entry should be called — not System1's."""
    market = _totals(213)
    fake_engine.active_markets = [market]
    # Pre-arm broker to mark the next signal as rejected.
    fake_engine.broker.last_entry_rejected = (market.ticker, "yes")
    fake_engine._process_market(market)
    # System 2 should have its reject path invoked
    assert ("reject", market.ticker, "yes") in fake_engine.totals_strategy.calls
    # System 1 should NOT have been touched
    assert ("reject", market.ticker, "yes") not in fake_engine.strategy.calls


def test_moneyline_dedups_competing_entry_signals(fake_engine):
    market = _moneyline()
    fake_engine.active_markets = [market]

    class StubSys1:
        def evaluate(self, **_kwargs):
            return [
                Signal(
                    signal_type=SignalType.ENTER_LONG,
                    ticker=market.ticker,
                    side="yes",
                    price=0.50,
                    reason="s1",
                    pattern_type="momentum",
                    metadata={"edge_score": 0.2},
                )
            ]

        def reject_entry(self, *_args):
            pass

        def _state_key(self, ticker, side):
            return f"{ticker}:{side}"

        _side_states = {}

    class StubKinetic:
        sports = ["nba"]

        def evaluate(self, _market, _gs):
            return [
                Signal(
                    signal_type=SignalType.ENTER_LONG,
                    ticker=market.ticker,
                    side="yes",
                    price=0.50,
                    reason="k",
                    pattern_type="kinetic_momentum",
                    metadata={"momentum_diff": 0.5},
                )
            ]

        def reject_entry(self, *_args):
            pass

    class DummyGS:
        status = "live"
        home_score = 10
        away_score = 8
        seconds_elapsed = 300

    class DummyNBALive:
        def get_state_for(self, _evt):
            return DummyGS()

    fake_engine.strategy = StubSys1()
    fake_engine.kinetic_strategy = StubKinetic()
    fake_engine.nba_live = DummyNBALive()
    fake_engine._process_market(market)
    enters = [s for s in fake_engine.broker.signals if s.signal_type == SignalType.ENTER_LONG]
    assert len(enters) == 1
