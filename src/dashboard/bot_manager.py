"""Background trading engine lifecycle for the web dashboard."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

from src.data.trading_store import TradingStore
from src.kalshi.client import KalshiClient
from src.trading.engine import TradingEngine

logger = logging.getLogger(__name__)


def resolve_mode(config: dict[str, Any], override: Optional[str] = None) -> str:
    return (
        override
        or os.getenv("TRADING_MODE")
        or config.get("trading", {}).get("mode", "paper")
    ).lower()


def build_client(config: dict[str, Any]) -> KalshiClient:
    """Resolve credentials and construct a KalshiClient.

    Resolution order (handled by credentials.resolve_credentials):
      1. UI-managed credentials in ~/.kalshi/credentials.json
      2. .env variables (KALSHI_API_KEY / KALSHI_PRIVATE_KEY_PATH / KALSHI_ENV)
    """
    from src.kalshi import credentials as creds_mod

    env, api_key, key_path = creds_mod.resolve_credentials()
    if not env:
        env = config.get("kalshi", {}).get("env", "demo")
    api_cfg = config.get("kalshi_api", {})

    if not api_key or not key_path:
        raise ValueError(
            f"Missing credentials for env '{env}'. Configure them in the Settings "
            "page of the dashboard, or in your .env file."
        )

    return KalshiClient(
        api_key_id=api_key,
        private_key_path=key_path,
        env=env,
        min_request_interval=float(api_cfg.get("min_request_interval_seconds", 0.35)),
        max_retries=int(api_cfg.get("max_retries", 4)),
    )


def connection_status(config: dict[str, Any]) -> dict[str, Any]:
    """Non-secret connection metadata for the settings panel.

    Merges UI-managed credentials (~/.kalshi/credentials.json) with .env
    fallback values so the settings page shows the full picture.
    """
    from src.kalshi import credentials as creds_mod

    payload = creds_mod.status_payload()
    active_env = payload["active_env"] or config.get("kalshi", {}).get("env", "demo")
    active = payload["envs"].get(active_env, {})
    cfg_env = config.get("kalshi", {}).get("env", "demo")
    live_enabled = os.getenv("LIVE_ENABLED", "false").lower() == "true"

    return {
        # Active-env summary (backwards-compatible top-level fields)
        "env": active_env,
        "api_key_configured": bool(active.get("api_key_hint")),
        "private_key_configured": bool(active.get("private_key_present")),
        "configured": bool(active.get("configured")),
        "live_enabled": live_enabled,
        "api_key_hint": active.get("api_key_hint", ""),
        "credential_source": active.get("source"),
        "config_env": cfg_env,
        "env_mismatch": cfg_env != active_env,
        # New per-env breakdown for the UI
        "credentials": payload,
    }


class BotManager:
    """Start/stop the trading engine as an asyncio background task."""

    def __init__(self, config: dict[str, Any], store: TradingStore, config_path: Optional[str] = None):
        self.config = config
        self.config_path = config_path
        self.store = store
        self._engine: Optional[TradingEngine] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._lock = asyncio.Lock()

        saved_mode = store.get_state("mode")
        if saved_mode:
            os.environ.setdefault("TRADING_MODE", saved_mode)

    @property
    def mode(self) -> str:
        return resolve_mode(self.config, self.store.get_state("mode"))

    def set_mode(self, mode: str) -> None:
        # live_dry uses the real API but skips order placement — safe to enable
        # without the LIVE_ENABLED gate so you can validate the prod pipeline.
        if mode not in ("alerts", "paper", "live_dry", "live"):
            raise ValueError(f"Invalid mode '{mode}'")
        if mode == "live" and os.getenv("LIVE_ENABLED", "false").lower() != "true":
            raise ValueError("Live mode requires LIVE_ENABLED=true in .env")
        self.store.set_state("mode", mode)
        os.environ["TRADING_MODE"] = mode

    async def start(self) -> dict[str, Any]:
        async with self._lock:
            if self.is_running:
                return self.status()

            self.reload_config()
            try:
                client = build_client(self.config)
            except ValueError as exc:
                self.store.set_bot_runtime(running=False, error=str(exc))
                raise

            mode = self.mode
            self._engine = TradingEngine(
                client=client,
                config=self.config,
                mode=mode,
            )
            self.store.set_bot_runtime(
                running=True,
                started_at=time.time(),
                error=None,
            )
            self._task = asyncio.create_task(self._run_engine())
            logger.info("Bot started in %s mode", mode)
            return self.status()

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            if self._engine:
                self._engine.stop(close_stores=False)
                self._engine = None
            if self._task:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
                self._task = None
            self.store.set_bot_runtime(running=False)
            logger.info("Bot stopped")
            return self.status()

    async def restart(self) -> dict[str, Any]:
        self.reload_config()
        await self.stop()
        return await self.start()

    async def close_position(self, pos_key: str, reason: str = "manual close") -> dict[str, Any]:
        """Close one open position safely, syncing in-memory broker + DB.

        Works whether or not the engine is currently running. When running, the
        in-memory PaperBroker handles the close so subsequent _sync calls don't
        resurrect the row. When stopped, we write the EXIT directly to the store.
        """
        try:
            ticker, side = pos_key.split(":", 1)
        except ValueError:
            raise ValueError(f"Invalid pos_key '{pos_key}', expected 'TICKER:side'")

        async with self._lock:
            if self._engine is not None:
                broker = getattr(self._engine, "broker", None)
                if broker is not None and hasattr(broker, "close_position_manually"):
                    trade = broker.close_position_manually(ticker, side, reason)
                    if trade is None:
                        return {"ok": False, "error": "position not found in broker"}
                    return {
                        "ok": True,
                        "ticker": ticker,
                        "exit_price": trade.price,
                        "pnl": trade.pnl,
                        "reason": reason,
                    }
            # Engine not running — write directly to the store.
            import time as _t
            import uuid as _uu
            positions = self.store.list_positions()
            match = next((p for p in positions if p.pos_key == pos_key), None)
            if match is None:
                return {"ok": False, "error": "position not found in store"}
            exit_price = match.current_price or match.entry_price
            pnl = (exit_price - match.entry_price) * match.count
            self.store.add_trade(
                trade_id=str(_uu.uuid4())[:8],
                ticker=match.ticker, side=match.side, action="sell",
                count=match.count, price=exit_price, pnl=pnl,
                timestamp=_t.time(), mode=self.mode,
                signal_type="EXIT", reason=reason,
            )
            self.store.remove_position(pos_key)
            return {
                "ok": True,
                "ticker": match.ticker,
                "exit_price": exit_price,
                "pnl": pnl,
                "reason": reason,
            }

    async def flatten_all_positions(self, reason: str = "manual flatten all") -> dict[str, Any]:
        """Close all currently-open positions (paper or live broker path)."""
        async with self._lock:
            if self._engine is not None:
                broker = getattr(self._engine, "broker", None)
                if broker is not None and hasattr(broker, "flatten_all_positions"):
                    return broker.flatten_all_positions(reason=reason)
            # Fallback: close all store positions (paper-like behavior)
            closed = []
            import time as _t
            import uuid as _uu
            for p in self.store.list_positions():
                exit_price = p.current_price or p.entry_price
                pnl = (exit_price - p.entry_price) * p.count
                self.store.add_trade(
                    trade_id=str(_uu.uuid4())[:8],
                    ticker=p.ticker,
                    side=p.side,
                    action="sell",
                    count=p.count,
                    price=exit_price,
                    pnl=pnl,
                    timestamp=_t.time(),
                    mode=self.mode,
                    signal_type="EXIT",
                    reason=reason,
                )
                self.store.remove_position(p.pos_key)
                closed.append(
                    {
                        "ok": True,
                        "ticker": p.ticker,
                        "exit_price": exit_price,
                        "pnl": pnl,
                    }
                )
            return {"ok": True, "closed": closed, "count": len(closed)}

    async def _run_engine(self) -> None:
        assert self._engine is not None
        try:
            self.store.set_bot_runtime(running=True, started_at=time.time(), error=None)
            await self._engine.run_loop(on_scan=self._on_scan)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Engine crashed: %s", exc)
            self.store.set_bot_runtime(running=False, error=str(exc))
        finally:
            if self._engine:
                self._engine.stop(close_stores=False)
            self._engine = None
            self._task = None
            self.store.set_bot_runtime(running=False)

    def _on_scan(self) -> None:
        self.store.set_bot_runtime(last_scan_at=time.time(), error=None)

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def status(self) -> dict[str, Any]:
        runtime = self.store.get_bot_runtime()
        runtime["mode"] = self.mode
        runtime["engine_active"] = self.is_running
        if self.is_running and runtime.get("started_at"):
            runtime["uptime_seconds"] = round(time.time() - runtime["started_at"], 1)
        else:
            runtime["uptime_seconds"] = 0
        return runtime

    async def test_connection(self) -> dict[str, Any]:
        info = connection_status(self.config)
        if not info["configured"]:
            return {
                "ok": False,
                "message": "API credentials not fully configured in .env",
                **info,
            }
        try:
            from src.dashboard.balance_sync import refresh_kalshi_balance

            balance_dollars = refresh_kalshi_balance(
                self.store,
                self.config,
                force=True,
                min_interval_seconds=0,
            )
            client = build_client(self.config)
            markets = client.get_markets(status="open", limit=1)
            if balance_dollars is None:
                raise ValueError(self.store.get_state("kalshi_balance_error") or "Balance fetch failed")
            return {
                "ok": True,
                "message": "Connected successfully",
                "balance_dollars": balance_dollars,
                "markets_sample": len(markets.get("markets", [])),
                **info,
            }
        except Exception as exc:
            return {
                "ok": False,
                "message": str(exc),
                **info,
            }

    def reload_config(self) -> dict[str, Any]:
        if not self.config_path:
            return self.config
        import yaml
        from pathlib import Path

        path = Path(self.config_path)
        if path.is_file():
            with path.open() as f:
                self.config = yaml.safe_load(f) or {}
        return self.config

    def scan_markets(self) -> list[dict[str, Any]]:
        self.reload_config()
        market_cfg = self.config.get("markets", {})
        # Prefer already-tracked engine markets when available; this avoids
        # expensive foreground rescans blocking the dashboard endpoint.
        if self._engine is not None and getattr(self._engine, "markets", None):
            markets = list(getattr(self._engine, "markets") or [])
        else:
            client = build_client(self.config)
            from src.markets.scanner import MarketScanner

            scanner = MarketScanner(
                client=client,
                allowed_sports=market_cfg.get("sports", ["nba", "ncaab", "wnba", "atp", "wta"]),
                min_volume_dollars=market_cfg.get("min_volume_dollars", 2_000_000),
                status=market_cfg.get("status", "open"),
                series_tickers=market_cfg.get("series_tickers"),
                max_pages_per_series=market_cfg.get("max_pages_per_series", 3),
                page_size=market_cfg.get("page_size", 50),
                page_delay_seconds=float(market_cfg.get("page_delay_seconds", 0.6)),
                live_only=bool(market_cfg.get("live_only", True)),
                live_window_hours=float(market_cfg.get("live_window_hours", 8.0)),
                include_all_sports_scan=bool(market_cfg.get("include_all_sports_scan", True)),
                max_global_scan_pages=int(market_cfg.get("max_global_scan_pages", 6)),
            )
            markets = scanner.scan(limit=market_cfg.get("scan_limit", 200))
        # Cache titles so positions/trades opened from these markets render
        # human-readably in the dashboard.
        for m in markets:
            if m.title:
                self.store.upsert_market_title(
                    ticker=m.ticker, title=m.title,
                    event_ticker=m.event_ticker, sport=m.sport,
                )
        return [
            {
                "ticker": m.ticker,
                "title": m.title,
                "sport": m.sport,
                "volume_dollars": round(m.volume_dollars, 0),
                "yes_bid": round(m.yes_bid, 4),
                "yes_ask": round(m.yes_ask, 4),
                "no_bid": round(max(0, 1 - m.yes_ask), 4),
                "no_ask": round(max(0, 1 - m.yes_bid), 4),
                "last_price": round(m.last_price, 4),
                "status": m.status,
                "live_state": m.live_state,
                "market_type": m.market_type,
                "totals_strike": m.totals_strike,
                "event_ticker": m.event_ticker,
            }
            for m in markets
        ]

    def totals_snapshot(self) -> dict[str, Any]:
        """Build a per-event NBA totals dashboard payload.

        Pulls the live NBA scoreboard from cdn.nba.com (with ESPN fallback),
        groups currently-tracked totals markets by event_ticker, and computes
        the System 2 fair-value model for each strike. Returns a dict shaped
        for the ``/api/totals`` endpoint.

        Reuses the running engine's ``nba_live`` + ``totals_strategy`` when
        available; otherwise spins up ephemeral instances from config so the
        dashboard works even before the bot is started.
        """
        from src.data.nba_live import NBALiveClient
        from src.markets.scanner import QualifiedMarket
        from src.strategy.system2_totals import System2TotalsEngine

        self.reload_config()
        sys2_cfg = self.config.get("strategy", {}).get("system2_totals", {}) or {}
        if not sys2_cfg.get("enabled"):
            return {"enabled": False, "events": []}

        # Prefer the engine's instances (warm cache, real config) when running.
        nba_live: Optional[NBALiveClient] = None
        totals_strategy: Optional[System2TotalsEngine] = None
        active_markets: list[QualifiedMarket] = []
        if self._engine is not None:
            nba_live = getattr(self._engine, "nba_live", None)
            totals_strategy = getattr(self._engine, "totals_strategy", None)
            active_markets = list(getattr(self._engine, "active_markets", []) or [])

        if nba_live is None:
            feed_cfg = sys2_cfg.get("feed") or {}
            nba_live = NBALiveClient(
                ttl_seconds=float(feed_cfg.get("ttl_seconds", 3.0)),
                request_timeout=float(feed_cfg.get("request_timeout_seconds", 5.0)),
                prefer_fallback=str(feed_cfg.get("primary", "cdn.nba.com")).lower()
                != "cdn.nba.com",
            )
        if totals_strategy is None:
            totals_strategy = System2TotalsEngine.from_config(sys2_cfg)

        # If the engine isn't running, scan markets fresh so we still have
        # something to show.
        if not active_markets:
            try:
                client = build_client(self.config)
                from src.markets.scanner import MarketScanner

                market_cfg = self.config.get("markets", {})
                scanner = MarketScanner(
                    client=client,
                    allowed_sports=market_cfg.get("sports", ["nba", "ncaab", "wnba", "atp", "wta"]),
                    min_volume_dollars=market_cfg.get("min_volume_dollars", 1_000_000),
                    status=market_cfg.get("status", "open"),
                    series_tickers=market_cfg.get("bot_series")
                    or market_cfg.get("series_tickers"),
                    max_pages_per_series=market_cfg.get("max_pages_per_series", 3),
                    page_size=market_cfg.get("page_size", 50),
                    page_delay_seconds=float(market_cfg.get("page_delay_seconds", 0.6)),
                    live_only=bool(market_cfg.get("live_only", True)),
                    live_window_hours=float(market_cfg.get("live_window_hours", 8.0)),
                )
                active_markets = list(scanner.scan(limit=market_cfg.get("bot_scan_limit", 50)))
            except Exception as exc:
                logger.warning("totals_snapshot scan failed: %s", exc)
                active_markets = []

        # Group totals markets by event_ticker
        events: dict[str, list[QualifiedMarket]] = {}
        for m in active_markets:
            if (
                m.market_type == "totals"
                and m.sport == "nba"
                and m.totals_strike is not None
            ):
                events.setdefault(m.event_ticker or m.ticker, []).append(m)

        out_events: list[dict[str, Any]] = []
        for event_ticker, markets_in_event in events.items():
            gs = nba_live.get_state_for(event_ticker)
            ladder_strikes = sorted({float(m.totals_strike) for m in markets_in_event})
            if gs is None:
                game_state_payload = None
            else:
                game_state_payload = {
                    "game_id": gs.game_id,
                    "home": gs.home_tricode,
                    "away": gs.away_tricode,
                    "home_score": gs.home_score,
                    "away_score": gs.away_score,
                    "total_score": gs.total_score,
                    "period": gs.period,
                    "clock_remaining": gs.clock_seconds_remaining,
                    "elapsed_total": gs.seconds_elapsed_total,
                    "remaining_total": gs.seconds_remaining_total,
                    "pace_per_min": round(gs.pace_per_min, 3),
                    "status": gs.status,
                    "source": gs.source,
                    "raw_status_text": gs.raw_status_text,
                }

            strikes_out: list[dict[str, Any]] = []
            for m in sorted(markets_in_event, key=lambda x: x.totals_strike or 0):
                fv = None
                edge_yes = edge_no = None
                if gs is not None:
                    fv = totals_strategy.fair_value_snapshot(m, gs, ladder_strikes)
                    if fv is not None:
                        edge_yes = round(fv.fair_p - m.yes_ask, 4)
                        no_ask = max(0, 1 - m.yes_bid)
                        edge_no = round((1 - fv.fair_p) - no_ask, 4)
                strikes_out.append(
                    {
                        "ticker": m.ticker,
                        "title": m.title,
                        "strike": m.totals_strike,
                        "bucket_low": fv.bucket_low if fv else None,
                        "bucket_high": fv.bucket_high if fv else None,
                        "yes_bid": round(m.yes_bid, 4),
                        "yes_ask": round(m.yes_ask, 4),
                        "no_bid": round(max(0, 1 - m.yes_ask), 4),
                        "no_ask": round(max(0, 1 - m.yes_bid), 4),
                        "fair_p": round(fv.fair_p, 4) if fv else None,
                        "expected_finish": round(fv.expected_finish, 2) if fv else None,
                        "sigma": round(fv.sigma, 2) if fv else None,
                        "pace_adj": round(fv.pace_adj, 3) if fv else None,
                        "edge_yes": edge_yes,
                        "edge_no": edge_no,
                    }
                )

            out_events.append(
                {
                    "event_ticker": event_ticker,
                    "game_state": game_state_payload,
                    "strikes": strikes_out,
                }
            )

        return {
            "enabled": True,
            "min_edge": totals_strategy.min_edge,
            "feed_source": nba_live.current_source(),
            "feed_age_seconds": nba_live.cache_age_seconds(),
            "events": out_events,
        }

    def kinetic_snapshot(self) -> dict[str, Any]:
        """Build a per-event kinetic momentum dashboard payload."""
        from src.data.nba_live import NBALiveClient
        from src.data.tennis_live import TennisLiveClient
        from src.markets.scanner import QualifiedMarket
        from src.strategy.system4_kinetic import System4KineticEngine

        self.reload_config()
        sys4_cfg = self.config.get("strategy", {}).get("system4_kinetic", {}) or {}
        if not sys4_cfg.get("enabled"):
            return {"enabled": False, "events": []}

        nba_live: Optional[NBALiveClient] = None
        tennis_live: Optional[TennisLiveClient] = None
        kinetic_strategy: Optional[System4KineticEngine] = None
        all_markets: list[QualifiedMarket] = []
        if self._engine is not None:
            nba_live = getattr(self._engine, "nba_live", None)
            tennis_live = getattr(self._engine, "tennis_live", None)
            kinetic_strategy = getattr(self._engine, "kinetic_strategy", None)
            all_markets = list(getattr(self._engine, "markets", []) or [])

        if kinetic_strategy is None:
            kinetic_strategy = System4KineticEngine.from_config(sys4_cfg)

        if nba_live is None and any(s in kinetic_strategy.sports for s in ["nba", "ncaab", "wnba"]):
            sys2_cfg = self.config.get("strategy", {}).get("system2_totals", {}) or {}
            feed_cfg = sys2_cfg.get("feed") or {}
            nba_live = NBALiveClient(
                ttl_seconds=float(feed_cfg.get("ttl_seconds", 3.0)),
                request_timeout=float(feed_cfg.get("request_timeout_seconds", 5.0)),
                prefer_fallback=str(feed_cfg.get("primary", "cdn.nba.com")).lower() != "cdn.nba.com",
            )
            
        if tennis_live is None and any(s in kinetic_strategy.sports for s in ["atp", "wta", "tennis"]):
            tennis_live = TennisLiveClient(ttl_seconds=5.0, request_timeout=5.0)

        # We use all_markets (which bypasses the volume filter) so the dashboard
        # always shows the kinetic math for live games, even if they are too small to trade.
        if not all_markets:
            try:
                # Do a fast, lightweight async scan of just the bot_series
                client = build_client(self.config)
                from src.markets.scanner import MarketScanner
                market_cfg = self.config.get("markets", {})
                scanner = MarketScanner(
                    client=client,
                    allowed_sports=market_cfg.get("sports", ["nba", "atp", "wta"]),
                    min_volume_dollars=0.0, # Bypass volume filter for display
                    status=market_cfg.get("status", "open"),
                    series_tickers=market_cfg.get("bot_series") or market_cfg.get("series_tickers"),
                    max_pages_per_series=1, # Just 1 page for speed
                    page_size=market_cfg.get("page_size", 50),
                    page_delay_seconds=0.1,
                    live_only=bool(market_cfg.get("live_only", True)),
                    live_window_hours=float(market_cfg.get("live_window_hours", 8.0)),
                )
                all_markets = list(scanner.scan(limit=market_cfg.get("bot_scan_limit", 50)))
            except Exception as exc:
                logger.warning("kinetic_snapshot scan failed: %s", exc)
                all_markets = []

        events: dict[str, list[QualifiedMarket]] = {}
        for m in all_markets:
            if m.market_type == "moneyline" and m.sport in kinetic_strategy.sports:
                events.setdefault(m.event_ticker or m.ticker, []).append(m)

        out_events: list[dict[str, Any]] = []
        for event_ticker, markets_in_event in events.items():
            # Figure out sport from the first market
            sport = markets_in_event[0].sport
            
            gs = None
            if sport in ["nba", "ncaab", "wnba"] and nba_live:
                gs = nba_live.get_state_for(event_ticker)
            elif sport in ["atp", "wta", "tennis"] and tennis_live:
                gs = tennis_live.get_state_for(event_ticker)
                
            if gs is None:
                continue

            # Update estimator
            estimator = kinetic_strategy._get_estimator(event_ticker)
            estimator.update(gs.seconds_elapsed, gs.home_score, gs.away_score)

            if sport == "nba":
                game_state_payload = {
                    "game_id": getattr(gs, "game_id", ""),
                    "home": getattr(gs, "home_tricode", ""),
                    "away": getattr(gs, "away_tricode", ""),
                    "home_score": gs.home_score,
                    "away_score": gs.away_score,
                    "period": gs.period,
                    "clock_remaining": getattr(gs, "clock_seconds_remaining", 0),
                    "status": gs.status,
                    "sport": sport
                }
                home_abbr = getattr(gs, "home_tricode", "")
                away_abbr = getattr(gs, "away_tricode", "")
                home_market = next((m for m in markets_in_event if m.ticker.endswith(home_abbr)), None)
                away_market = next((m for m in markets_in_event if m.ticker.endswith(away_abbr)), None)
            else:
                # Tennis
                game_state_payload = {
                    "game_id": getattr(gs, "match_id", ""),
                    "home": getattr(gs, "home_name", ""),
                    "away": getattr(gs, "away_name", ""),
                    "home_score": gs.home_score,
                    "away_score": gs.away_score,
                    "period": gs.period,
                    "clock_remaining": None,
                    "status": gs.status,
                    "sport": sport
                }
                home_name = getattr(gs, "home_name", "")
                away_name = getattr(gs, "away_name", "")
                home_abbr = home_name.split()[-1][:3].upper() if home_name else "XXX"
                away_abbr = away_name.split()[-1][:3].upper() if away_name else "YYY"
                home_market = next((m for m in markets_in_event if m.ticker.endswith(home_abbr) or m.ticker.endswith(home_name.upper())), None)
                away_market = next((m for m in markets_in_event if m.ticker.endswith(away_abbr) or m.ticker.endswith(away_name.upper())), None)

            out_events.append({
                "event_ticker": event_ticker,
                "game_state": game_state_payload,
                "kinetic_energy": round(estimator.total_kinetic_energy, 4),
                "momentum_diff": round(estimator.momentum_differential, 4),
                "home_lambda": round(estimator.lambda_home, 4),
                "away_lambda": round(estimator.lambda_away, 4),
                "home_market": {
                    "ticker": home_market.ticker,
                    "yes_ask": round(home_market.yes_ask, 4),
                } if home_market else None,
                "away_market": {
                    "ticker": away_market.ticker,
                    "yes_ask": round(away_market.yes_ask, 4),
                } if away_market else None,
            })

        return {
            "enabled": True,
            "threshold": kinetic_strategy.momentum_threshold,
            "events": out_events,
        }
