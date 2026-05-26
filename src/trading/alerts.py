"""Alert-only mode — log and optionally webhook notify."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

import requests

from src.data.trading_store import TradingStore
from src.strategy.signals import Signal

logger = logging.getLogger(__name__)


class AlertBroker:
    """No order placement; emit signals to console and optional webhook."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        store: Optional[TradingStore] = None,
        mode: str = "alerts",
    ):
        self.webhook_url = webhook_url
        self.store = store
        self.mode = mode
        self.alert_count = 0

    def handle_signal(self, signal: Signal) -> None:
        self.alert_count += 1
        msg = str(signal)
        logger.info("ALERT: %s", msg)
        print(f"[ALERT] {msg}")

        if self.store:
            self.store.add_signal(
                signal_id=str(uuid.uuid4())[:8],
                ticker=signal.ticker,
                signal_type=signal.signal_type.value,
                side=signal.side,
                price=signal.price,
                reason=signal.reason,
                pattern_type=signal.pattern_type or "",
                timestamp=time.time(),
                mode=self.mode,
            )
            self.store.sync_bot_status(mode=self.mode, realized_pnl=0.0)

        if self.webhook_url:
            try:
                requests.post(
                    self.webhook_url,
                    json={"text": msg, "signal": signal.signal_type.value, "ticker": signal.ticker},
                    timeout=10,
                )
            except requests.RequestException as exc:
                logger.warning("Webhook delivery failed: %s", exc)

    def get_status(self) -> dict:
        return {"mode": "alerts", "alerts_sent": self.alert_count}
