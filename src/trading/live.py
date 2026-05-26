"""Live order placement via Kalshi API with safety guards."""

from __future__ import annotations

import logging
import os
import time
import uuid as _uuid
from dataclasses import dataclass, field
from typing import Optional

from src.data.trading_store import TradingStore
from src.kalshi.client import KalshiClient
from src.markets.scanner import infer_sport_from_ticker
from src.trading.learning_gate import LearningGate
from src.trading.risk import RiskManager
from src.strategy.signals import Signal, SignalType

logger = logging.getLogger(__name__)


@dataclass
class LiveBroker:
    """Place real orders with position and loss limits."""

    client: KalshiClient
    max_position_size: int = 10
    max_daily_loss: float = 100.0
    default_count: int = 1
    live_enabled: bool = False
    store: Optional[TradingStore] = None
    risk: Optional[RiskManager] = None
    learning_gate: Optional[LearningGate] = None
    cooldown_after_stop_seconds: float = 300.0
    # Dry-run mode: connect to live API (real prices, balance, positions) but
    # short-circuit actual order placement. Logs "WOULD HAVE PLACED" instead.
    # Stores trades with mode="live_dry" so they're visible but distinct.
    dry_run: bool = False
    daily_pnl: float = 0.0
    _day: str = field(default_factory=lambda: time.strftime("%Y-%m-%d"))
    orders_placed: list[dict] = field(default_factory=list)
    _open_entries: dict[str, dict] = field(default_factory=dict)
    _cooldown_until: dict[str, float] = field(default_factory=dict)
    _last_watch_fingerprint: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Set by handle_signal when an ENTER_LONG is rejected by any gate
    # (cooldown, learning, risk). The engine reads this after each
    # broker.handle_signal() call and tells the strategy to roll its state
    # back from IN_POSITION to BASELINE_SET, otherwise the strategy emits
    # phantom SCALE_OUT/EXIT signals later. Mirrors PaperBroker.
    last_entry_rejected: Optional[tuple[str, str]] = None

    @property
    def _trade_mode(self) -> str:
        return "live_dry" if self.dry_run else "live"

    def _create_order(self, **kwargs) -> dict:
        """Place a real Kalshi order, or simulate one in dry-run mode.

        Returns a dict shaped like a Kalshi order response so callers can
        treat both paths uniformly.
        """
        if self.dry_run:
            simulated = {
                "order_id": f"dry-{_uuid.uuid4().hex[:8]}",
                "ticker": kwargs.get("ticker"),
                "side": kwargs.get("side"),
                "action": kwargs.get("action"),
                "count": kwargs.get("count"),
                "yes_price_dollars": kwargs.get("yes_price_dollars"),
                "no_price_dollars": kwargs.get("no_price_dollars"),
                "status": "DRY_RUN",
                "client_order_id": kwargs.get("client_order_id"),
            }
            logger.info(
                "DRY-RUN ORDER (no capital impact): %s %s %d×%s @ %s",
                kwargs.get("action"), kwargs.get("side"), kwargs.get("count"),
                kwargs.get("ticker"),
                kwargs.get("yes_price_dollars") or kwargs.get("no_price_dollars"),
            )
            return simulated
        return self.client.create_order(**kwargs)

    def _record_signal(self, signal: Signal) -> Optional[str]:
        """Persist a signal with WATCH dedup (mirrors PaperBroker behavior)."""
        if signal.signal_type == SignalType.WATCH:
            key = f"{signal.ticker}:{signal.side}"
            reason_root = (signal.reason or "").split("(")[0].strip()
            fingerprint = (signal.pattern_type or "", reason_root)
            if self._last_watch_fingerprint.get(key) == fingerprint:
                return None
            self._last_watch_fingerprint[key] = fingerprint
        else:
            self._last_watch_fingerprint.pop(f"{signal.ticker}:{signal.side}", None)

        signal_id = str(_uuid.uuid4())[:8]
        if not self.store:
            return signal_id
        self.store.add_signal(
            signal_id=signal_id,
            ticker=signal.ticker,
            signal_type=signal.signal_type.value,
            side=signal.side,
            price=signal.price,
            reason=signal.reason,
            pattern_type=signal.pattern_type or "",
            timestamp=time.time(),
            mode=self._trade_mode,
        )
        return signal_id

    def _check_safety(self) -> bool:
        # Dry-run bypasses the LIVE_ENABLED gate because no capital is at risk.
        if not self.dry_run and not self.live_enabled and os.getenv("LIVE_ENABLED", "false").lower() != "true":
            logger.error("Live trading blocked: set LIVE_ENABLED=true to enable")
            return False
        if self.risk and self.risk.trading_halted():
            logger.error("Daily loss limit reached (%.2f)", self.risk.max_daily_loss_usd)
            return False
        today = time.strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self.daily_pnl = 0.0
        if self.daily_pnl <= -self.max_daily_loss:
            logger.error("Daily loss limit reached (%.2f)", self.max_daily_loss)
            return False
        return True

    def handle_signal(self, signal: Signal) -> Optional[dict]:
        # WATCH / EXIT / SCALE_OUT: persist immediately and dispatch.
        # ENTER_LONG: defer persistence until ALL gates pass — otherwise blocked
        # entries appear in the signal log as if they happened (misleading) and
        # the strategy stays IN_POSITION based on a signal that never executed.
        if signal.signal_type == SignalType.WATCH:
            self._record_signal(signal)
            return None
        if not self._check_safety():
            return None

        if signal.signal_type == SignalType.EXIT:
            self._record_signal(signal)
            return self._exit_position(signal)

        if signal.signal_type == SignalType.SCALE_OUT:
            self._record_signal(signal)
            fraction = float(signal.metadata.get("fraction", 0.70)) if signal.metadata else 0.70
            return self._scale_out_position(signal, fraction)

        side = signal.side

        def _block_entry(reason: str) -> None:
            if self.store:
                self.store.add_signal(
                    signal_id=str(_uuid.uuid4())[:8],
                    ticker=signal.ticker,
                    signal_type="WATCH",
                    side=side,
                    price=signal.price,
                    reason=reason,
                    pattern_type=signal.pattern_type or "",
                    timestamp=time.time(),
                    mode=self._trade_mode,
                )
            self.last_entry_rejected = (signal.ticker, side)

        self.last_entry_rejected = None

        # Cooldown gate — block re-entry on a ticker that recently exited at a loss
        cooldown_until = self._cooldown_until.get(signal.ticker, 0.0)
        if signal.signal_type == SignalType.ENTER_LONG and cooldown_until > time.time():
            remaining = int(cooldown_until - time.time())
            logger.info(
                "Cooldown active on %s — %ds remaining (recent stop-loss)",
                signal.ticker, remaining,
            )
            _block_entry(f"cooldown: {remaining}s remaining after recent stop-loss")
            return None

        action = "buy"
        fill_estimate = signal.price

        pattern_type = signal.pattern_type or ""
        sport = infer_sport_from_ticker(signal.ticker)
        learning_mult = 1.0
        if self.learning_gate and pattern_type:
            learn = self.learning_gate.evaluate(pattern_type, sport)
            if not learn.allowed:
                logger.warning(
                    "LEARNING BLOCK live entry: %s — %s",
                    signal.ticker,
                    learn.reason,
                )
                _block_entry(f"learning gate: {learn.reason}")
                return None
            learning_mult = learn.size_multiplier

        open_positions: list[dict] = []
        if self.risk:
            try:
                balance = self.client.get_balance()
                bal_cents = float(balance.get("balance", 0))
                self.risk.update_bankroll(bal_cents / 100.0)
                positions = self.client.get_positions()
                for pos in positions.get("market_positions", []):
                    for side_key in ("yes", "no"):
                        cnt = int(float(pos.get(f"{side_key}_count_fp") or 0))
                        if cnt > 0:
                            open_positions.append({"entry_price": signal.price, "count": cnt})
            except Exception:
                pass
            decision = self.risk.check_entry(signal, fill_estimate, open_positions)
            if not decision.allowed:
                logger.warning("RISK BLOCK live entry: %s — %s", signal.ticker, decision.reason)
                _block_entry(f"risk gate: {decision.reason}")
                return None
            count = decision.count
            size_mult = float(signal.metadata.get("size_multiplier", 1.0) or 1.0)
            size_mult *= learning_mult
            if size_mult > 1.0:
                cap = self.risk.max_contracts_per_order
                count = min(int(count * size_mult), cap, self.max_position_size)
            elif size_mult < 1.0:
                count = max(1, int(count * size_mult))
        else:
            count = max(1, int(min(self.default_count, self.max_position_size) * learning_mult))

        price_str = f"{fill_estimate:.4f}"

        body_side = side
        kwargs: dict = {
            "ticker": signal.ticker,
            "side": body_side,
            "action": action,
            "count": count,
            "client_order_id": str(_uuid.uuid4())[:20],
        }
        if body_side == "yes":
            kwargs["yes_price_dollars"] = price_str
        else:
            kwargs["no_price_dollars"] = price_str

        # All gates passed — NOW persist the entry signal so its signal_id
        # can be attached to _open_entries for learning attribution at exit.
        signal_id = self._record_signal(signal)

        try:
            resp = self._create_order(**kwargs)
            order = resp.get("order", resp)
            self.orders_placed.append(order)
            if self.store:
                self.store.add_trade(
                    trade_id=str(order.get("order_id", _uuid.uuid4())[:8]),
                    ticker=signal.ticker,
                    side=side,
                    action=action,
                    count=count,
                    price=signal.price,
                    pnl=0.0,
                    timestamp=time.time(),
                    mode=self._trade_mode,
                    signal_type=signal.signal_type.value,
                    reason=signal.reason,
                )
            logger.info("%s ORDER: %s", "DRY-RUN" if self.dry_run else "LIVE", order)
            pos_key = f"{signal.ticker}:{side}"
            self._open_entries[pos_key] = {
                "signal_id": signal_id or "",
                "entry_price": signal.price,
                "pattern_type": signal.pattern_type or "",
                "sport": infer_sport_from_ticker(signal.ticker),
                "opened_at": time.time(),
                # Tracks scale-out PnL booked while this position is open.
                # On final exit, this is added to the exit PnL so the trade's
                # full lifecycle PnL is reported to learning.
                "realized_partial_pnl": 0.0,
            }
            return order
        except Exception as exc:
            logger.error("Order failed: %s", exc)
            return None

    def _scale_out_position(self, signal: Signal, fraction: float) -> Optional[dict]:
        """Sell `fraction` of the current position; keep the rest as a runner.

        Mirrors PaperBroker._scale_out_position. Requires qty >= 2 — 1-contract
        positions can't be split. The position remains open with reduced qty
        and the strategy continues to trail under the runner_ceiling.
        """
        try:
            positions = self.client.get_positions(ticker=signal.ticker)
            market_positions = positions.get("market_positions", [])
            for pos in market_positions:
                if pos.get("ticker") != signal.ticker:
                    continue
                for side_key in ("yes", "no"):
                    if signal.side != side_key:
                        continue
                    count = int(float(pos.get(f"{side_key}_count_fp") or 0))
                    if count < 2:
                        logger.info(
                            "Scale-out skipped on %s — qty=%d, need >= 2 to split",
                            signal.ticker, count,
                        )
                        return None
                    sell_count = max(1, min(count - 1, int(count * fraction)))
                    order = self._create_order(
                        ticker=signal.ticker,
                        side=side_key,
                        action="sell",
                        count=sell_count,
                        client_order_id=str(_uuid.uuid4())[:20],
                    )
                    logger.info(
                        "LIVE SCALE-OUT: sold %d/%d of %s (runner=%d)",
                        sell_count, count, signal.ticker, count - sell_count,
                    )
                    # Track partial PnL on the entry record so the final exit
                    # can report total trade PnL (scale-out + exit) to learning.
                    pos_key = f"{signal.ticker}:{signal.side}"
                    entry_info = self._open_entries.get(pos_key)
                    partial_pnl = 0.0
                    if entry_info:
                        partial_pnl = (
                            (signal.price - entry_info.get("entry_price", signal.price))
                            * sell_count
                        )
                        entry_info["realized_partial_pnl"] = (
                            entry_info.get("realized_partial_pnl", 0.0) + partial_pnl
                        )
                    if self.store:
                        self.store.add_trade(
                            trade_id=str(order.get("order_id", _uuid.uuid4())[:8]),
                            ticker=signal.ticker,
                            side=signal.side,
                            action="sell",
                            count=sell_count,
                            price=signal.price,
                            pnl=partial_pnl,
                            timestamp=time.time(),
                            mode=self._trade_mode,
                            signal_type=signal.signal_type.value,
                            reason=signal.reason,
                        )
                    return order
        except Exception as exc:
            logger.error("Scale-out failed: %s", exc)
        return None

    def _exit_position(self, signal: Signal) -> Optional[dict]:
        pos_key = f"{signal.ticker}:{signal.side}"
        entry_info = self._open_entries.pop(pos_key, None)
        try:
            positions = self.client.get_positions(ticker=signal.ticker)
            market_positions = positions.get("market_positions", [])
            for pos in market_positions:
                pos_ticker = pos.get("ticker")
                if pos_ticker != signal.ticker:
                    continue
                # Close YES or NO position
                for side_key in ("yes", "no"):
                    count = int(float(pos.get(f"{side_key}_count_fp") or pos.get(f"position_{side_key}") or 0))
                    if count <= 0:
                        continue
                    if signal.side != side_key:
                        continue
                    order = self._create_order(
                        ticker=signal.ticker,
                        side=side_key,
                        action="sell",
                        count=min(count, self.max_position_size),
                        client_order_id=str(_uuid.uuid4())[:20],
                    )
                    if self.store and entry_info:
                        entry_price = float(entry_info.get("entry_price", signal.price))
                        exit_price = signal.price
                        exit_pnl = (exit_price - entry_price) * count
                        partial_pnl = float(entry_info.get("realized_partial_pnl", 0.0))
                        # Total trade PnL across the entire position lifecycle:
                        # final exit + any scale-outs taken along the way.
                        total_trade_pnl = exit_pnl + partial_pnl
                        # Mirror PaperBroker: cooldown on net non-profitable
                        # trades. A trade that scaled out for profit then
                        # trailed out flat should NOT trigger cooldown.
                        if total_trade_pnl <= 0 and self.cooldown_after_stop_seconds > 0:
                            self._cooldown_until[signal.ticker] = (
                                time.time() + self.cooldown_after_stop_seconds
                            )
                            logger.info(
                                "Cooldown set on %s for %ds after non-profitable trade "
                                "(net PnL=%.4f, exit=%.4f, scale-out=%.4f)",
                                signal.ticker,
                                int(self.cooldown_after_stop_seconds),
                                total_trade_pnl, exit_pnl, partial_pnl,
                            )
                        self.store.record_signal_outcome(
                            outcome_id=str(_uuid.uuid4())[:8],
                            signal_id=entry_info.get("signal_id", ""),
                            ticker=signal.ticker,
                            sport=entry_info.get("sport") or infer_sport_from_ticker(signal.ticker),
                            pattern_type=entry_info.get("pattern_type") or signal.pattern_type or "",
                            entry_price=entry_price,
                            exit_price=exit_price,
                            pnl=total_trade_pnl,
                            entry_timestamp=float(entry_info.get("opened_at", time.time())),
                            exit_timestamp=time.time(),
                            exit_reason=signal.reason,
                        )
                    return order
        except Exception as exc:
            logger.error("Exit failed: %s", exc)
        return None

    def get_status(self) -> dict:
        status: dict = {
            "mode": "live",
            "live_enabled": self.live_enabled,
            "orders_placed": len(self.orders_placed),
            "daily_pnl": self.daily_pnl,
        }
        try:
            balance = self.client.get_balance()
            balance_val = balance.get("balance", balance)
            status["balance"] = balance_val
            if isinstance(balance_val, (int, float)):
                live_balance = float(balance_val) / 100.0
            elif isinstance(balance_val, dict):
                live_balance = float(balance_val.get("balance", 0)) / 100.0
            else:
                live_balance = None
            positions = self.client.get_positions()
            status["positions"] = positions.get("market_positions", [])
            if self.store:
                self.store.sync_bot_status(
                    mode=self._trade_mode,
                    realized_pnl=self.daily_pnl,
                    live_balance=live_balance,
                )
        except Exception as exc:
            status["error"] = str(exc)
        return status
