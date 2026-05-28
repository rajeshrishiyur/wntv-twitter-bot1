"""Local web dashboard for bankroll, PnL, positions, and signals."""

from __future__ import annotations

import os
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.dashboard.balance_sync import balance_poll_loop, refresh_kalshi_balance
from src.dashboard.bot_manager import BotManager, connection_status
from src.data.trading_store import TradingStore
from src.supervisor.portfolio_supervisor import PortfolioSupervisor

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"
REFRESH_SECONDS = int(os.getenv("DASHBOARD_REFRESH_SECONDS", "5"))


class ModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(alerts|paper|live_dry|live)$")
    confirm_live: bool = False


def create_app(
    store: Optional[TradingStore] = None,
    config: Optional[dict[str, Any]] = None,
    config_path: Optional[str] = None,
) -> FastAPI:
    data_cfg = (config or {}).get("data", {})
    trading_cfg = (config or {}).get("trading", {})
    db_path = data_cfg.get("trading_db_path", "data/trading.db")
    initial_bankroll = float(trading_cfg.get("initial_bankroll", 1000.0))

    _store = store or TradingStore(sqlite_path=db_path, initial_bankroll=initial_bankroll)
    _owns_store = store is None
    _config = config or {}
    _bot = BotManager(config=_config, store=_store, config_path=config_path)
    _supervisor = PortfolioSupervisor(store=_store, config=_config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        import asyncio

        dashboard_cfg = _config.get("dashboard", {})
        balance_interval = float(dashboard_cfg.get("balance_refresh_seconds", 10))
        supervisor_cfg = (_config.get("supervisor") or {})
        supervisor_enabled = bool(supervisor_cfg.get("enabled", True))
        supervisor_interval = float(supervisor_cfg.get("interval_seconds", 60))
        refresh_kalshi_balance(_store, _config, force=True, min_interval_seconds=0)
        balance_task = asyncio.create_task(
            balance_poll_loop(_store, _config, interval_seconds=balance_interval)
        )
        async def _supervisor_loop() -> None:
            while True:
                try:
                    _supervisor.analyze()
                except Exception as exc:
                    _store.set_state("supervisor_error", str(exc))
                await asyncio.sleep(max(10.0, supervisor_interval))

        supervisor_task = asyncio.create_task(_supervisor_loop()) if supervisor_enabled else None
        yield
        balance_task.cancel()
        if supervisor_task:
            supervisor_task.cancel()
        try:
            await balance_task
        except asyncio.CancelledError:
            pass
        if supervisor_task:
            try:
                await supervisor_task
            except asyncio.CancelledError:
                pass
        if _bot.is_running:
            await _bot.stop()
        if _owns_store:
            _store.close()

    app = FastAPI(title="Kalshi Sports Bot Dashboard", version="2.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def page_context(active: str) -> dict[str, Any]:
        return {
            "active_page": active,
            "refresh_seconds": REFRESH_SECONDS,
            "mode": _bot.mode,
        }

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "dashboard.html", page_context("dashboard")
        )

    @app.get("/markets", response_class=HTMLResponse)
    async def markets_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "markets.html", page_context("markets")
        )

    @app.get("/positions", response_class=HTMLResponse)
    async def positions_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "positions.html", page_context("positions")
        )

    @app.get("/signals", response_class=HTMLResponse)
    async def signals_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "signals.html", page_context("signals")
        )

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "settings.html", page_context("settings")
        )

    @app.get("/bot", response_class=HTMLResponse)
    async def bot_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "bot.html", page_context("bot")
        )

    @app.get("/api/status")
    async def api_status() -> JSONResponse:
        dashboard_cfg = _config.get("dashboard", {})
        balance_interval = float(dashboard_cfg.get("balance_refresh_seconds", 10))
        refresh_kalshi_balance(
            _store,
            _config,
            min_interval_seconds=balance_interval,
        )
        data = _store.snapshot()
        bot_status = _bot.status()
        data["bot"] = bot_status
        data["connection"] = connection_status(_config)
        from src.config.mode_config import effective_config

        mode = (_store.get_state("mode") or "paper").lower()
        eff = effective_config(_config, mode)
        risk_cfg = eff.get("risk", {})
        trading_cfg = eff.get("trading", {})
        policy_cfg = eff.get("policy", {})
        data["daily_pnl"] = round(_store.today_realized_pnl(mode=data.get("mode")), 2)
        data["daily_profit_target_usd"] = float(
            risk_cfg.get("daily_profit_target_usd", trading_cfg.get("daily_profit_target_usd", 50.0))
        )
        data["max_daily_loss_usd"] = float(
            risk_cfg.get("max_daily_loss_usd", trading_cfg.get("max_daily_loss", 100.0))
        )
        data["min_cash_reserve_usd"] = float(risk_cfg.get("min_cash_reserve_usd", 0.0))
        data["min_balance_to_trade_usd"] = float(risk_cfg.get("min_balance_to_trade_usd", 0.0))
        data["weekly_max_drawdown_usd"] = float(risk_cfg.get("weekly_max_drawdown_usd", 0.0))
        data["daily_stop_win_usd"] = float(risk_cfg.get("daily_stop_win_usd", 0.0))
        data["policy_version"] = policy_cfg.get("active_version")
        data["credential_source"] = data["connection"].get("credential_source")
        data["env_mismatch"] = bool(data["connection"].get("env_mismatch"))
        sup_raw = _store.get_state("supervisor_payload")
        if sup_raw:
            try:
                data["supervisor"] = json.loads(sup_raw)
            except Exception:
                data["supervisor"] = None
        else:
            data["supervisor"] = None
        data["supervisor_last_run"] = float(_store.get_state("supervisor_last_run") or 0)
        data["supervisor_error"] = _store.get_state("supervisor_error") or None
        # When bot runs in live/live_dry, prefer real broker positions over stale DB.
        mode_now = (data.get("mode") or "").lower()
        if mode_now in ("live", "live_dry") and getattr(_bot, "_engine", None) is not None:
            try:
                broker_status = _bot._engine.broker.get_status()
                raw_positions = broker_status.get("positions") or []
                if raw_positions:
                    converted: list[dict[str, Any]] = []
                    for p in raw_positions:
                        ticker = str(p.get("ticker") or "")
                        yes_cnt = int(float(p.get("yes_count_fp") or 0))
                        no_cnt = int(float(p.get("no_count_fp") or 0))
                        yes_price = float(p.get("yes_price") or p.get("last_price") or 0.0)
                        if yes_cnt > 0:
                            converted.append(
                                {
                                    "ticker": ticker,
                                    "title": _store.get_market_title(ticker),
                                    "side": "yes",
                                    "count": yes_cnt,
                                    "entry_price": yes_price,
                                    "current_price": yes_price,
                                    "unrealized_pnl": 0.0,
                                    "opened_at": 0,
                                    "peak_price": yes_price,
                                    "trough_price": yes_price,
                                    "pattern_type": "",
                                    "sport": "",
                                }
                            )
                        if no_cnt > 0:
                            no_price = max(0.0, 1.0 - yes_price) if yes_price > 0 else float(p.get("no_price") or 0.0)
                            converted.append(
                                {
                                    "ticker": ticker,
                                    "title": _store.get_market_title(ticker),
                                    "side": "no",
                                    "count": no_cnt,
                                    "entry_price": no_price,
                                    "current_price": no_price,
                                    "unrealized_pnl": 0.0,
                                    "opened_at": 0,
                                    "peak_price": no_price,
                                    "trough_price": no_price,
                                    "pattern_type": "",
                                    "sport": "",
                                }
                            )
                    if converted:
                        data["positions"] = converted
                        data["open_positions"] = len(converted)
                        data["positions_source"] = "kalshi_live"
            except Exception:
                pass
        return JSONResponse(data)

    @app.get("/api/oracle/edge")
    async def api_oracle_edge(entry_price: float = 0.50) -> JSONResponse:
        """Bayesian edge ranks by pattern×sport at a reference entry price."""
        from src.math.edge import evaluate_bayesian_edge
        from src.config.mode_config import effective_config

        mode = (_store.get_state("mode") or "paper").lower()
        eff = effective_config(_config, mode)
        learn = eff.get("learning", {})
        rows = []
        for stat in _store.get_pattern_stats(min_samples=1):
            outcomes = _store.list_signal_outcomes(
                limit=500,
                pattern_type=stat["pattern_type"],
                sport=stat["sport"] or None,
            )
            pnls = [o.pnl for o in outcomes]
            edge = evaluate_bayesian_edge(
                pnls,
                entry_price,
                alpha0=float(learn.get("prior_alpha", 2)),
                beta0=float(learn.get("prior_beta", 2)),
                min_samples=int(learn.get("min_samples", 10)),
                min_prob_profitable=float(learn.get("min_prob_profitable", 0.55)),
                fractional_kelly=float(learn.get("fractional_kelly", 0.25)),
                max_mult=float(learn.get("max_size_multiplier", 2)),
            )
            rows.append({**stat, **{
                "posterior_pi": round(edge.posterior_pi, 4),
                "prob_profitable": round(edge.prob_profitable, 4),
                "kelly_fraction": round(edge.kelly_fraction, 4),
                "size_multiplier": round(edge.size_multiplier, 3),
                "oracle_allowed": edge.allowed,
                "oracle_reason": edge.reason,
            }})
        rows.sort(key=lambda r: r["prob_profitable"], reverse=True)
        return JSONResponse({
            "entry_price": entry_price,
            "patterns": rows[:30],
        })

    @app.post("/api/balance/refresh")
    async def api_balance_refresh() -> JSONResponse:
        balance = refresh_kalshi_balance(_store, _config, force=True, min_interval_seconds=0)
        if balance is None:
            err = _store.get_state("kalshi_balance_error") or "Unable to fetch Kalshi balance"
            return JSONResponse({"ok": False, "message": err}, status_code=400)
        return JSONResponse({"ok": True, "balance_dollars": balance})

    @app.get("/api/bot/status")
    async def api_bot_status() -> JSONResponse:
        return JSONResponse(_bot.status())

    @app.get("/api/supervisor")
    async def api_supervisor() -> JSONResponse:
        payload = _supervisor.analyze()
        return JSONResponse(payload)

    @app.post("/api/bot/start")
    async def api_bot_start() -> JSONResponse:
        try:
            status = await _bot.start()
            return JSONResponse({"ok": True, **status})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bot/stop")
    async def api_bot_stop() -> JSONResponse:
        status = await _bot.stop()
        return JSONResponse({"ok": True, **status})

    @app.post("/api/positions/{pos_key:path}/close")
    async def api_close_position(pos_key: str) -> JSONResponse:
        try:
            result = await _bot.close_position(pos_key, reason="manual close (dashboard)")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not result.get("ok"):
            raise HTTPException(status_code=404, detail=result.get("error", "close failed"))
        return JSONResponse(result)

    @app.post("/api/positions/flatten")
    async def api_flatten_positions() -> JSONResponse:
        result = await _bot.flatten_all_positions(reason="manual flatten all (dashboard)")
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("errors") or "flatten failed")
        return JSONResponse(result)

    @app.get("/api/mode")
    async def api_get_mode() -> JSONResponse:
        info = connection_status(_config)
        return JSONResponse({
            "mode": _bot.mode,
            "live_enabled": info["live_enabled"],
            "bot_running": _bot.is_running,
        })

    @app.post("/api/mode")
    async def api_set_mode(body: ModeRequest) -> JSONResponse:
        conn = connection_status(_config)
        if body.mode in ("live", "live_dry") and not conn.get("configured"):
            raise HTTPException(
                status_code=400,
                detail="Live modes require configured credentials for active environment",
            )
        if body.mode == "live":
            if not body.confirm_live:
                raise HTTPException(
                    status_code=400,
                    detail="Live mode requires confirm_live=true",
                )
            if not conn["live_enabled"]:
                raise HTTPException(
                    status_code=400,
                    detail="Live mode requires LIVE_ENABLED=true in .env",
                )
        try:
            _bot.set_mode(body.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        restarted = False
        if _bot.is_running:
            await _bot.restart()
            restarted = True

        return JSONResponse({
            "ok": True,
            "mode": _bot.mode,
            "restarted": restarted,
        })

    @app.get("/api/markets")
    async def api_markets() -> JSONResponse:
        try:
            markets = _bot.scan_markets()
            return JSONResponse({"ok": True, "markets": markets, "count": len(markets)})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/totals")
    async def api_totals() -> JSONResponse:
        """NBA totals strike-ladder snapshot with model fair values + edges.

        Returns ``{enabled, min_edge, feed_source, feed_age_seconds, events:[{
            event_ticker, game_state, strikes: [{strike, fair_p, edge_yes, ...}]
        }]}``. The dashboard's Totals tab calls this on the ``REFRESH_SECONDS``
        cadence.
        """
        try:
            payload = _bot.totals_snapshot()
            return JSONResponse({"ok": True, **payload})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/kinetic")
    async def api_kinetic() -> JSONResponse:
        """NBA kinetic momentum snapshot."""
        try:
            payload = _bot.kinetic_snapshot()
            return JSONResponse({"ok": True, **payload})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/totals", response_class=HTMLResponse)
    async def totals_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "totals.html", page_context("totals")
        )

    @app.get("/kinetic", response_class=HTMLResponse)
    async def kinetic_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "kinetic.html", page_context("kinetic")
        )

    @app.get("/api/settings")
    async def api_settings() -> JSONResponse:
        return JSONResponse(connection_status(_config))

    @app.post("/api/settings/test")
    async def api_test_connection() -> JSONResponse:
        result = await _bot.test_connection()
        status = 200 if result.get("ok") else 400
        return JSONResponse(result, status_code=status)

    @app.get("/api/credentials")
    async def api_credentials() -> JSONResponse:
        from src.kalshi import credentials as creds_mod
        return JSONResponse(creds_mod.status_payload())

    @app.post("/api/credentials/{env}")
    async def api_save_credentials(env: str, body: dict) -> JSONResponse:
        """Save (api_key_id, private_key_pem) for an environment.

        Body: {"api_key_id": "...", "private_key_pem": "-----BEGIN ..."}
        The PEM is written to ~/.kalshi/{env}_key.pem with mode 0600.
        """
        from src.kalshi import credentials as creds_mod
        try:
            saved = creds_mod.save(
                env=env,
                api_key_id=str(body.get("api_key_id", "")),
                private_key_pem=str(body.get("private_key_pem", "")),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({
            "ok": True,
            "env": saved.env,
            "api_key_hint": saved.api_key_hint,
            "private_key_path": saved.private_key_path,
            "message": f"Saved {env.upper()} credentials",
        })

    @app.delete("/api/credentials/{env}")
    async def api_delete_credentials(env: str) -> JSONResponse:
        from src.kalshi import credentials as creds_mod
        removed = creds_mod.delete(env)
        if not removed:
            raise HTTPException(status_code=404, detail=f"No credentials stored for {env}")
        return JSONResponse({"ok": True, "message": f"Removed {env.upper()} credentials"})

    @app.post("/api/credentials/active")
    async def api_set_active_env(body: dict) -> JSONResponse:
        """Switch the active environment. The bot will reconnect on next start."""
        from src.kalshi import credentials as creds_mod
        env = str(body.get("env", ""))
        try:
            creds_mod.set_active_env(env)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({
            "ok": True,
            "active_env": env,
            "message": f"Active environment set to {env.upper()}. Restart the bot to apply.",
        })

    @app.post("/api/credentials/{env}/test")
    async def api_test_env_credentials(env: str) -> JSONResponse:
        """Test connection for a specific environment without changing the active one."""
        from src.kalshi import credentials as creds_mod
        from src.kalshi.client import KalshiClient
        try:
            stored = creds_mod.get(env)
            if stored is None or not stored.configured:
                raise ValueError(f"No credentials configured for {env}")
            api_cfg = _config.get("kalshi_api", {})
            client = KalshiClient(
                api_key_id=stored.api_key_id,
                private_key_path=stored.private_key_path,
                env=env,
                min_request_interval=float(api_cfg.get("min_request_interval_seconds", 0.35)),
                max_retries=int(api_cfg.get("max_retries", 4)),
            )
            bal = client.get_balance()
            return JSONResponse({
                "ok": True,
                "env": env,
                "balance_cents": float(bal.get("balance", 0)),
                "balance_dollars": round(float(bal.get("balance", 0)) / 100.0, 2),
                "message": f"{env.upper()} connection OK",
            })
        except Exception as exc:
            return JSONResponse(
                {"ok": False, "env": env, "message": str(exc)},
                status_code=400,
            )

    @app.get("/api/trades")
    async def api_trades(
        limit: int = Query(100, ge=1, le=500),
        ticker: Optional[str] = None,
        mode: Optional[str] = None,
        action: Optional[str] = None,
    ) -> JSONResponse:
        trades = _store.list_trades(limit=limit, ticker=ticker, mode=mode, action=action)
        titles = _store.get_market_titles([t.ticker for t in trades])
        return JSONResponse({
            "trades": [
                {
                    "trade_id": t.trade_id,
                    "ticker": t.ticker,
                    "title": titles.get(t.ticker, ""),
                    "side": t.side,
                    "action": t.action,
                    "count": t.count,
                    "price": round(t.price, 4),
                    "pnl": round(t.pnl, 4),
                    "timestamp": t.timestamp,
                    "mode": t.mode,
                    "signal_type": t.signal_type,
                    "reason": t.reason,
                }
                for t in trades
            ],
            "count": len(trades),
        })

    @app.get("/api/signals")
    async def api_signals(
        limit: int = Query(100, ge=1, le=500),
        ticker: Optional[str] = None,
        pattern_type: Optional[str] = None,
        signal_type: Optional[str] = None,
    ) -> JSONResponse:
        signals = _store.list_signals(
            limit=limit,
            ticker=ticker,
            pattern_type=pattern_type,
            signal_type=signal_type,
        )
        titles = _store.get_market_titles([s.ticker for s in signals])
        return JSONResponse({
            "signals": [
                {
                    "signal_id": s.signal_id,
                    "ticker": s.ticker,
                    "title": titles.get(s.ticker, ""),
                    "signal_type": s.signal_type,
                    "side": s.side,
                    "price": round(s.price, 4),
                    "reason": s.reason,
                    "pattern_type": s.pattern_type,
                    "timestamp": s.timestamp,
                    "mode": s.mode,
                }
                for s in signals
            ],
            "count": len(signals),
        })

    @app.get("/api/learning/stats")
    async def api_learning_stats() -> JSONResponse:
        from src.trading.learning_gate import LearningGate

        stats = _store.get_pattern_stats()
        gate = LearningGate.from_config(_config, store=_store)
        return JSONResponse(
            {
                "pattern_stats": stats,
                "count": len(stats),
                "thresholds": gate.thresholds(),
            }
        )

    return app
