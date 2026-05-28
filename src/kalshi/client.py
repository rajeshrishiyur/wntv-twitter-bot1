"""Kalshi REST + WebSocket client for demo and production environments."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator, Callable, Optional
from urllib.parse import urlencode

import requests
import websockets

from src.kalshi.auth import auth_headers, load_private_key

logger = logging.getLogger(__name__)

ENV_URLS = {
    "demo": {
        "rest": "https://external-api.demo.kalshi.co/trade-api/v2",
        "ws": "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2",
    },
    "prod": {
        "rest": "https://external-api.kalshi.com/trade-api/v2",
        "ws": "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
    },
}


class KalshiClient:
    """Thin wrapper around Kalshi Trade API v2."""

    def __init__(
        self,
        api_key_id: str,
        private_key_path: str,
        env: str = "demo",
        session: Optional[requests.Session] = None,
        *,
        min_request_interval: float = 0.35,
        max_retries: int = 4,
    ):
        if env not in ENV_URLS:
            raise ValueError(f"Unknown env '{env}'. Use demo or prod.")
        self.api_key_id = api_key_id
        self.private_key = load_private_key(private_key_path)
        self.env = env
        self.base_url = ENV_URLS[env]["rest"]
        self.ws_url = ENV_URLS[env]["ws"]
        self.session = session or requests.Session()
        # Avoid inheriting OS/IDE proxy settings that can break Kalshi API calls
        # with tunnel/proxy errors on local desktop setups.
        self.session.trust_env = False
        self._ws_sign_path = "/trade-api/ws/v2"
        self.min_request_interval = min_request_interval
        self.max_retries = max_retries
        self._last_request_at = 0.0

    def _throttle(self) -> None:
        elapsed = time.time() - self._last_request_at
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
        auth: bool = False,
    ) -> dict[str, Any]:
        query = f"?{urlencode(params)}" if params else ""
        full_path = f"{path}{query}"
        url = f"{self.base_url}{path}"

        for attempt in range(self.max_retries + 1):
            self._throttle()
            headers: dict[str, str] = {}
            if auth:
                sign_path = path if path.startswith("/trade-api/") else f"/trade-api/v2{path}"
                headers = auth_headers(self.api_key_id, self.private_key, method, sign_path)
            else:
                headers["Content-Type"] = "application/json"

            response = self.session.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                headers=headers,
                timeout=30,
            )
            self._last_request_at = time.time()

            if response.status_code == 429 and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = float(retry_after)
                else:
                    delay = min(2.0 * (2 ** attempt), 30.0)
                logger.warning(
                    "Kalshi rate limit on %s %s — retrying in %.1fs (attempt %d/%d)",
                    method,
                    full_path,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
                continue

            if not response.ok:
                logger.error("Kalshi API error %s %s: %s", method, full_path, response.text)
                response.raise_for_status()
            if response.text:
                return response.json()
            return {}

        return {}

    def get_markets(
        self,
        *,
        status: Optional[str] = None,
        series_ticker: Optional[str] = None,
        event_ticker: Optional[str] = None,
        limit: int = 200,
        cursor: Optional[str] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
        if event_ticker:
            params["event_ticker"] = event_ticker
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/markets", params=params)

    def get_market(self, ticker: str) -> dict[str, Any]:
        return self._request("GET", f"/markets/{ticker}")

    def get_orderbook(self, ticker: str, depth: int = 10) -> dict[str, Any]:
        return self._request("GET", f"/markets/{ticker}/orderbook", params={"depth": depth})

    def get_events(
        self,
        *,
        status: Optional[str] = None,
        series_ticker: Optional[str] = None,
        with_nested_markets: bool = True,
        limit: int = 200,
        cursor: Optional[str] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "limit": limit,
            "with_nested_markets": str(with_nested_markets).lower(),
        }
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/events", params=params)

    def get_series_list(
        self,
        *,
        category: Optional[str] = None,
        include_volume: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"include_volume": str(include_volume).lower()}
        if category:
            params["category"] = category
        return self._request("GET", "/series", params=params)

    def get_balance(self) -> dict[str, Any]:
        return self._request("GET", "/portfolio/balance", auth=True)

    def get_positions(self, *, ticker: Optional[str] = None) -> dict[str, Any]:
        params = {"ticker": ticker} if ticker else None
        return self._request("GET", "/portfolio/positions", params=params, auth=True)

    def get_orders(
        self,
        *,
        ticker: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if status:
            params["status"] = status
        return self._request("GET", "/portfolio/orders", params=params, auth=True)

    def create_order(
        self,
        *,
        ticker: str,
        side: str,
        action: str,
        count: int = 1,
        yes_price_dollars: Optional[str] = None,
        no_price_dollars: Optional[str] = None,
        client_order_id: Optional[str] = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "ticker": ticker,
            "side": side,
            "action": action,
            "count": count,
        }
        if yes_price_dollars is not None:
            body["yes_price_dollars"] = yes_price_dollars
        if no_price_dollars is not None:
            body["no_price_dollars"] = no_price_dollars
        if client_order_id:
            body["client_order_id"] = client_order_id
        return self._request("POST", "/portfolio/orders", json_body=body, auth=True)

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/portfolio/orders/{order_id}", auth=True)

    def ws_auth_headers(self) -> dict[str, str]:
        return auth_headers(self.api_key_id, self.private_key, "GET", self._ws_sign_path)

    async def stream_ticker(
        self,
        market_tickers: list[str],
        on_message: Callable[[dict[str, Any]], None],
    ) -> None:
        """Subscribe to ticker channel for real-time price updates."""
        headers = self.ws_auth_headers()
        async with websockets.connect(self.ws_url, additional_headers=headers) as ws:
            subscribe = {
                "id": 1,
                "cmd": "subscribe",
                "params": {
                    "channels": ["ticker"],
                    "market_tickers": market_tickers,
                },
            }
            await ws.send(json.dumps(subscribe))
            logger.info("WebSocket subscribed to %d tickers", len(market_tickers))

            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                on_message(msg)

    async def poll_prices(
        self,
        tickers: list[str],
        interval: float,
        on_price: Callable[[str, float, float], None],
    ) -> AsyncIterator[None]:
        """Fallback polling loop when WebSocket is unavailable."""
        while True:
            for ticker in tickers:
                try:
                    market = self.get_market(ticker)
                    m = market.get("market", market)
                    yes_bid = float(m.get("yes_bid_dollars") or 0)
                    yes_ask = float(m.get("yes_ask_dollars") or 0)
                    mid = (yes_bid + yes_ask) / 2 if yes_bid and yes_ask else float(
                        m.get("last_price_dollars") or 0
                    )
                    on_price(ticker, mid, asyncio.get_event_loop().time())
                except Exception as exc:
                    logger.warning("Poll failed for %s: %s", ticker, exc)
            yield
            await asyncio.sleep(interval)
