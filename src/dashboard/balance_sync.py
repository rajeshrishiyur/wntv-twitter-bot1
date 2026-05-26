"""Fetch and cache live Kalshi account balance for the dashboard."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from src.dashboard.bot_manager import build_client, connection_status
from src.data.trading_store import TradingStore

logger = logging.getLogger(__name__)


def fetch_kalshi_balance(config: dict[str, Any]) -> Optional[float]:
    """Return account balance in dollars, or None if credentials/API unavailable."""
    info = connection_status(config)
    if not info.get("configured"):
        return None

    client = build_client(config)
    balance = client.get_balance()
    return round(float(balance.get("balance", 0)) / 100.0, 2)


def refresh_kalshi_balance(
    store: TradingStore,
    config: dict[str, Any],
    *,
    force: bool = False,
    min_interval_seconds: float = 10.0,
) -> Optional[float]:
    """
    Fetch Kalshi balance if due and persist to the trading store.

    Returns the latest balance in dollars, or None on failure.
    """
    info = connection_status(config)
    if not info.get("configured"):
        return None

    now = time.time()
    last_raw = store.get_state("kalshi_balance_fetched_at")
    if not force and last_raw and now - float(last_raw) < min_interval_seconds:
        cached = store.get_state("live_balance")
        return float(cached) if cached else None

    try:
        balance_dollars = fetch_kalshi_balance(config)
        if balance_dollars is None:
            return None
        store.set_live_balance(balance_dollars)
        store.set_state("kalshi_balance_fetched_at", str(now))
        store.set_state("kalshi_balance_error", "")
        logger.debug("Kalshi balance updated: $%.2f", balance_dollars)
        return balance_dollars
    except Exception as exc:
        logger.warning("Kalshi balance fetch failed: %s", exc)
        store.set_state("kalshi_balance_error", str(exc))
        cached = store.get_state("live_balance")
        return float(cached) if cached else None


async def balance_poll_loop(
    store: TradingStore,
    config: dict[str, Any],
    interval_seconds: float = 10.0,
) -> None:
    """Background loop that keeps Kalshi balance fresh while the dashboard runs."""
    import asyncio

    dashboard_cfg = config.get("dashboard", {})
    interval = float(dashboard_cfg.get("balance_refresh_seconds", interval_seconds))

    while True:
        refresh_kalshi_balance(
            store,
            config,
            force=True,
            min_interval_seconds=0,
        )
        await asyncio.sleep(interval)
