"""Tests for dashboard API and UI routes."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src.dashboard.app import create_app
from src.data.trading_store import TradingStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "trading.db"
    s = TradingStore(str(db_path), initial_bankroll=500.0)
    s.sync_bot_status(mode="paper", realized_pnl=12.5, markets_tracked=3)
    yield s
    s.close()


@pytest.fixture
def client(store):
    app = create_app(
        store=store,
        config={
            "data": {"trading_db_path": store.path},
            "trading": {"initial_bankroll": 500.0},
            "markets": {"sports": ["nba", "atp"], "min_volume_dollars": 2_000_000},
            "kalshi": {"env": "demo"},
        },
    )
    return TestClient(app)


def test_dashboard_api_status(client, store):
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "paper"
    assert data["initial_bankroll"] == 500.0
    assert data["realized_pnl"] == 12.5
    assert data["markets_tracked"] == 3
    assert "running" in data
    assert "bot" in data
    assert "connection" in data


def test_dashboard_home_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Kalshi Sports Bot" in resp.text
    assert "Dashboard" in resp.text


@pytest.mark.parametrize(
    "path,title",
    [
        ("/markets", "Markets"),
        ("/positions", "Positions"),
        ("/signals", "Signal Log"),
        ("/settings", "Settings"),
        ("/bot", "Bot Control"),
    ],
)
def test_ui_pages_load(client, path, title):
    resp = client.get(path)
    assert resp.status_code == 200
    assert title in resp.text


def test_static_assets(client):
    resp = client.get("/static/css/app.css")
    assert resp.status_code == 200
    assert "sidebar" in resp.text


def test_api_mode_get_and_set(client):
    resp = client.get("/api/mode")
    assert resp.status_code == 200
    assert resp.json()["mode"] == "paper"

    resp = client.post("/api/mode", json={"mode": "alerts", "confirm_live": False})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "alerts"


def test_api_mode_live_requires_confirm(client):
    resp = client.post("/api/mode", json={"mode": "live", "confirm_live": False})
    assert resp.status_code == 400


def test_api_learning_stats(client, store):
    store.record_signal_outcome(
        "o1", "s1", "KXNBA-1", "nba", "double_bottom",
        0.55, 0.60, 0.05, 1.0, 2.0, "exit",
    )
    resp = client.get("/api/learning/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] >= 1
    assert data["pattern_stats"][0]["pattern_type"] == "double_bottom"


def test_api_trades_and_signals(client, store):
    store.add_trade(
        "t1", "KXNBA-1", "yes", "buy", 1, 0.55, 0.0,
        timestamp=1_700_000_000.0, mode="paper", signal_type="ENTER_LONG",
    )
    store.add_signal(
        "s1", "KXNBA-1", "ENTER_LONG", "yes", 0.55,
        "breakout", "double_bottom", 1_700_000_000.0, "paper",
    )

    trades = client.get("/api/trades?limit=10")
    assert trades.status_code == 200
    assert trades.json()["count"] >= 1

    signals = client.get("/api/signals?pattern_type=double")
    assert signals.status_code == 200
    assert signals.json()["count"] >= 1


def test_api_settings(client):
    resp = client.get("/api/settings")
    assert resp.status_code == 200
    data = resp.json()
    assert "env" in data
    assert "configured" in data


def test_bot_start_stop_without_credentials(client):
    resp = client.post("/api/bot/start")
    assert resp.status_code == 400

    status = client.get("/api/bot/status")
    assert status.status_code == 200
    assert status.json()["running"] is False


def test_bot_start_with_mocked_client(client):
    with patch("src.dashboard.bot_manager.build_client") as mock_build:
        mock_client = mock_build.return_value
        mock_client.get_markets.return_value = {"markets": []}
        mock_client.get_events.return_value = {"events": []}

        with patch("src.trading.engine.TradingEngine") as MockEngine:
            instance = MockEngine.return_value
            instance.scan_markets.return_value = []
            instance.run_loop = AsyncMock()

            resp = client.post("/api/bot/start")
            assert resp.status_code == 200
            assert resp.json()["running"] is True

            resp = client.post("/api/bot/stop")
            assert resp.status_code == 200
            assert resp.json()["running"] is False
