"""Live order placement via Kalshi API with safety guards."""

from __future__ import annotations

import logging
import os
import time
import uuid as _uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

from src.data.trading_store import TradingStore
from src.kalshi.client import KalshiClient
from src.markets.scanner import infer_sport_from_ticker
from src.trading.game_limit import (
    release_game_entry_slot,
    reserve_game_entry_slot,
)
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
    _event_buy_counts: dict[str, int] = field(default_factory=dict)
    max_api_failures_before_halt: int = 3
    max_order_failures_before_halt: int = 3
    max_quote_age_seconds: float = 25.0
    _api_failures: int = 0
    _order_failures: int = 0
    _halted_until: float = 0.0
    _halt_reason: str = ""
    session_start_hour_utc: int = 0
    session_end_hour_utc: int = 24
    _pending_entry_keys: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.store and not self._event_buy_counts:
            self._event_buy_counts = self.store.event_buy_counts(self._trade_mode)
        self._sync_safety_state()

    def _sync_safety_state(self) -> None:
        if not self.store:
            return
        self.store.set_state("live_safety_halted", "true" if self._halted_until > time.time() else "false")
        self.store.set_state("live_safety_reason", self._halt_reason or "")
        self.store.set_state("live_api_failures", str(self._api_failures))
        self.store.set_state("live_order_failures", str(self._order_failures))

    def _halt_entries(self, reason: str, cooldown_seconds: float = 300.0) -> None:
        self._halt_reason = reason
        self._halted_until = max(self._halted_until, time.time() + cooldown_seconds)
        logger.error("LIVE SAFETY HALT: %s (for %.0fs)", reason, cooldown_seconds)
        self._sync_safety_state()

    def _clear_halt_if_elapsed(self) -> None:
        if self._halted_until and time.time() >= self._halted_until:
            self._halted_until = 0.0
            self._halt_reason = ""
            self._sync_safety_state()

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
        try:
            order = self.client.create_order(**kwargs)
            self._order_failures = 0
            self._sync_safety_state()
            return order
        except Exception:
            self._order_failures += 1
            self._sync_safety_state()
            if self._order_failures >= self.max_order_failures_before_halt:
                self._halt_entries(
                    f"Order failures >= {self.max_order_failures_before_halt}",
                    cooldown_seconds=900.0,
                )
            raise

    def _fetch_live_context(self, ticker: str) -> tuple[float, list[dict], float, float, float]:
        """Return (balance_usd, open_positions, yes_bid, yes_ask, quote_age_seconds)."""
        now = time.time()
        try:
            balance = self.client.get_balance()
            bal_cents = float(balance.get("balance", 0))
            balance_usd = bal_cents / 100.0
            positions = self.client.get_positions()
            open_positions: list[dict] = []
            for pos in positions.get("market_positions", []):
                for side_key in ("yes", "no"):
                    cnt = int(float(pos.get(f"{side_key}_count_fp") or 0))
                    if cnt > 0:
                        entry = float(pos.get("last_price") or pos.get("yes_price") or 0.5)
                        open_positions.append({"entry_price": entry, "count": cnt})

            market_resp = self.client.get_market(ticker)
            market = market_resp.get("market", market_resp)
            yes_bid = float(market.get("yes_bid_dollars") or 0)
            yes_ask = float(market.get("yes_ask_dollars") or 0)
            last_updated = (
                market.get("last_updated_time")
                or market.get("updated_time")
                or market.get("updated_at")
                or market.get("close_time")
            )
            quote_age = 0.0
            if last_updated:
                try:
                    if isinstance(last_updated, (int, float)):
                        quote_age = max(0.0, now - float(last_updated))
                    else:
                        ts = str(last_updated).strip()
                        if ts.endswith("Z"):
                            ts = ts[:-1] + "+00:00"
                        dt = datetime.fromisoformat(ts).astimezone(timezone.utc)
                        quote_age = max(0.0, now - dt.timestamp())
                except Exception:
                    quote_age = 0.0
            self._api_failures = 0
            self._sync_safety_state()
            return balance_usd, open_positions, yes_bid, yes_ask, quote_age
        except Exception as exc:
            self._api_failures += 1
            self._sync_safety_state()
            logger.warning("Live context fetch failed: %s", exc)
            if self._api_failures >= self.max_api_failures_before_halt:
                self._halt_entries(
                    f"API failures >= {self.max_api_failures_before_halt}",
                    cooldown_seconds=900.0,
                )
            raise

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
        hour = time.gmtime().tm_hour
        if self.session_start_hour_utc == self.session_end_hour_utc:
            in_window = True
        elif self.session_start_hour_utc < self.session_end_hour_utc:
            in_window = self.session_start_hour_utc <= hour < self.session_end_hour_utc
        else:
            in_window = hour >= self.session_start_hour_utc or hour < self.session_end_hour_utc
        if not in_window:
            logger.info(
                "Outside live trading window UTC %02d:00-%02d:00",
                self.session_start_hour_utc,
                self.session_end_hour_utc,
            )
            return False
        self._clear_halt_if_elapsed()
        if self._halted_until > time.time():
            logger.error("Live entries halted: %s", self._halt_reason or "safety halt")
            return False
        # Dry-run bypasses the LIVE_ENABLED gate because no capital is at risk.
        if not self.dry_run and not self.live_enabled and os.getenv("LIVE_ENABLED", "false").lower() != "true":
            logger.error("Live trading blocked: set LIVE_ENABLED=true to enable")
            return False
        if self.risk and self.risk.trading_halted():
            logger.error("Daily loss limit reached (%.2f)", self.risk.max_daily_loss_usd)
            self._halt_entries(self.risk.halt_reason or "Risk manager halted trading", cooldown_seconds=600.0)
            return False
        today = time.strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self.daily_pnl = 0.0
        if self.daily_pnl <= -self.max_daily_loss:
            logger.error("Daily loss limit reached (%.2f)", self.max_daily_loss)
            self._halt_entries("Live broker daily loss limit reached", cooldown_seconds=600.0)
            return False
        return True

    def _has_live_position(self, ticker: str, side: str) -> bool:
        """Check if an actual live position exists for ticker/side."""
        try:
            positions = self.client.get_positions(ticker=ticker).get("market_positions", [])
            for pos in positions:
                if pos.get("ticker") != ticker:
                    continue
                cnt = int(float(pos.get(f"{side}_count_fp") or 0))
                if cnt > 0:
                    return True
        except Exception:
            return False
        return False

    def _sync_live_positions_to_store(self, *, mode: Optional[str] = None) -> None:
        """Mirror current Kalshi live positions into store for dashboard safety."""
        if not self.store:
            return
        mode = mode or self._trade_mode
        try:
            payload = self.client.get_positions()
            market_positions = payload.get("market_positions", [])
            for pos in market_positions:
                ticker = str(pos.get("ticker") or "")
                if not ticker:
                    continue
                yes_cnt = int(float(pos.get("yes_count_fp") or 0))
                no_cnt = int(float(pos.get("no_count_fp") or 0))
                current_yes = float(pos.get("yes_price") or pos.get("last_price") or 0)
                if yes_cnt > 0:
                    key = f"{ticker}:yes"
                    entry = (
                        self._open_entries.get(key, {}).get("entry_price")
                        or float(pos.get("yes_price") or pos.get("last_price") or 0)
                    )
                    unreal = (current_yes - entry) * yes_cnt
                    self.store.upsert_position(
                        pos_key=key,
                        ticker=ticker,
                        side="yes",
                        count=yes_cnt,
                        entry_price=entry,
                        current_price=current_yes,
                        unrealized_pnl=unreal,
                        opened_at=float(self._open_entries.get(key, {}).get("opened_at", time.time())),
                        pattern_type=self._open_entries.get(key, {}).get("pattern_type", ""),
                        sport=self._open_entries.get(key, {}).get("sport", infer_sport_from_ticker(ticker)),
                        entry_signal_id=self._open_entries.get(key, {}).get("signal_id", ""),
                        realized_partial_pnl=float(
                            self._open_entries.get(key, {}).get("realized_partial_pnl", 0.0)
                        ),
                    )
                if no_cnt > 0:
                    key = f"{ticker}:no"
                    current_no = max(0.0, 1.0 - current_yes) if current_yes > 0 else float(pos.get("no_price") or 0)
                    entry = (
                        self._open_entries.get(key, {}).get("entry_price")
                        or float(pos.get("no_price") or current_no or 0)
                    )
                    unreal = (current_no - entry) * no_cnt
                    self.store.upsert_position(
                        pos_key=key,
                        ticker=ticker,
                        side="no",
                        count=no_cnt,
                        entry_price=entry,
                        current_price=current_no,
                        unrealized_pnl=unreal,
                        opened_at=float(self._open_entries.get(key, {}).get("opened_at", time.time())),
                        pattern_type=self._open_entries.get(key, {}).get("pattern_type", ""),
                        sport=self._open_entries.get(key, {}).get("sport", infer_sport_from_ticker(ticker)),
                        entry_signal_id=self._open_entries.get(key, {}).get("signal_id", ""),
                        realized_partial_pnl=float(
                            self._open_entries.get(key, {}).get("realized_partial_pnl", 0.0)
                        ),
                    )
        except Exception as exc:
            logger.debug("Live position sync failed: %s", exc)

    def handle_signal(self, signal: Signal) -> Optional[dict]:
        # WATCH / EXIT / SCALE_OUT: persist immediately and dispatch.
        # ENTER_LONG: defer persistence until ALL gates pass — otherwise blocked
        # entries appear in the signal log as if they happened (misleading) and
        # the strategy stays IN_POSITION based on a signal that never executed.
        if signal.signal_type == SignalType.WATCH:
            self._record_signal(signal)
            return None

        if signal.signal_type == SignalType.EXIT:
            self._record_signal(signal)
            return self._exit_position(signal)

        if signal.signal_type == SignalType.SCALE_OUT:
            self._record_signal(signal)
            fraction = float(signal.metadata.get("fraction", 0.70)) if signal.metadata else 0.70
            return self._scale_out_position(signal, fraction)

        if not self._check_safety():
            return None

        side = signal.side
        pos_key = f"{signal.ticker}:{side}"

        def _block_entry(reason: str) -> None:
            if self.store:
                self.store.set_state("live_last_decision", f"BLOCK:{signal.ticker}:{reason}")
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
        if pos_key in self._pending_entry_keys:
            _block_entry("pending entry already in-flight")
            return None
        if pos_key in self._open_entries or self._has_live_position(signal.ticker, side):
            _block_entry("already in live position")
            return None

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

        blocked, game_reason, event_key = reserve_game_entry_slot(
            self.store, self.risk, signal.ticker, self._trade_mode, self._event_buy_counts
        )
        if blocked:
            logger.info("Game entry limit reached for %s", signal.ticker)
            _block_entry(game_reason)
            return None

        action = "buy"
        fill_estimate = signal.price
        live_balance_usd = None
        quote_yes_bid = 0.0
        quote_yes_ask = 0.0
        quote_age_seconds = 0.0

        pattern_type = signal.pattern_type or ""
        sport = infer_sport_from_ticker(signal.ticker)
        learning_mult = 1.0
        confidence_tier = "B"
        if self.learning_gate and pattern_type:
            learn = self.learning_gate.evaluate(
                pattern_type, sport, entry_price=fill_estimate
            )
            if not learn.allowed:
                logger.warning(
                    "LEARNING BLOCK live entry: %s — %s",
                    signal.ticker,
                    learn.reason,
                )
                release_game_entry_slot(self._event_buy_counts, event_key)
                _block_entry(f"learning gate: {learn.reason}")
                return None
            learning_mult = learn.size_multiplier
            confidence_tier = learn.confidence_tier or "B"

        open_positions: list[dict] = []
        if self.risk:
            try:
                (
                    live_balance_usd,
                    open_positions,
                    quote_yes_bid,
                    quote_yes_ask,
                    quote_age_seconds,
                ) = self._fetch_live_context(signal.ticker)
                self.risk.update_bankroll(live_balance_usd)
                q = self.risk.check_market_quality(
                    yes_bid=quote_yes_bid,
                    yes_ask=quote_yes_ask,
                    quote_age_seconds=quote_age_seconds,
                    max_quote_age_seconds=self.max_quote_age_seconds,
                )
                if not q.allowed:
                    release_game_entry_slot(self._event_buy_counts, event_key)
                    _block_entry(f"risk gate: {q.reason}")
                    return None
                if signal.side == "yes" and quote_yes_ask > 0:
                    fill_estimate = quote_yes_ask
                elif signal.side == "no" and quote_yes_bid > 0:
                    fill_estimate = max(0.01, 1.0 - quote_yes_bid)
            except Exception as exc:
                release_game_entry_slot(self._event_buy_counts, event_key)
                _block_entry(f"live context failed: {exc}")
                return None
            decision = self.risk.check_entry(signal, fill_estimate, open_positions)
            if not decision.allowed:
                logger.warning("RISK BLOCK live entry: %s — %s", signal.ticker, decision.reason)
                release_game_entry_slot(self._event_buy_counts, event_key)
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
            if confidence_tier == "A":
                count = min(count, 1)
            # Final survival clamp: never spend below hard cash reserve.
            balance_for_clamp = live_balance_usd if live_balance_usd is not None else self.risk.bankroll_usd
            reserve_floor = max(
                self.risk.min_cash_reserve_usd,
                balance_for_clamp * (self.risk.min_account_reserve_pct / 100.0),
            )
            spendable = max(0.0, balance_for_clamp - reserve_floor)
            by_cash = int(spendable / max(fill_estimate, 0.01))
            count = min(count, by_cash)
            if balance_for_clamp <= self.risk.low_equity_cutoff_usd:
                count = min(count, 1)
            if count < 1:
                release_game_entry_slot(self._event_buy_counts, event_key)
                _block_entry(
                    f"risk gate: reserve floor ${reserve_floor:.2f} blocks entry at balance ${balance_for_clamp:.2f}"
                )
                return None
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
            self._pending_entry_keys.add(pos_key)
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
                if event_key:
                    self._event_buy_counts[event_key] = self.store.count_buy_trades_for_event(
                        event_key, self._trade_mode
                    )
            logger.info("%s ORDER: %s", "DRY-RUN" if self.dry_run else "LIVE", order)
            if self.store:
                self.store.set_state(
                    "live_last_decision",
                    f"ALLOW:{signal.ticker}:{side}:count={count}:tier={confidence_tier}",
                )
            self._open_entries[pos_key] = {
                "signal_id": signal_id or "",
                "entry_price": fill_estimate,
                "pattern_type": signal.pattern_type or "",
                "sport": infer_sport_from_ticker(signal.ticker),
                "opened_at": time.time(),
                # Tracks scale-out PnL booked while this position is open.
                # On final exit, this is added to the exit PnL so the trade's
                # full lifecycle PnL is reported to learning.
                "realized_partial_pnl": 0.0,
                "confidence_tier": confidence_tier,
            }
            self._sync_live_positions_to_store()
            return order
        except Exception as exc:
            logger.error("Order failed: %s", exc)
            release_game_entry_slot(self._event_buy_counts, event_key)
            return None
        finally:
            self._pending_entry_keys.discard(pos_key)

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
                    self.daily_pnl += partial_pnl
                    if self.risk:
                        self.risk.record_pnl(partial_pnl)
                    self._sync_live_positions_to_store()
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
                        self.store.add_trade(
                            trade_id=str(order.get("order_id", _uuid.uuid4())[:8]),
                            ticker=signal.ticker,
                            side=signal.side,
                            action="sell",
                            count=min(count, self.max_position_size),
                            price=exit_price,
                            pnl=total_trade_pnl,
                            timestamp=time.time(),
                            mode=self._trade_mode,
                            signal_type=signal.signal_type.value,
                            reason=signal.reason,
                        )
                        self.daily_pnl += total_trade_pnl
                        if self.risk:
                            self.risk.record_pnl(total_trade_pnl)
                    if self.store:
                        self.store.remove_position(pos_key)
                    self._sync_live_positions_to_store()
                    return order
        except Exception as exc:
            logger.error("Exit failed: %s", exc)
        return None

    def close_position_manually(self, ticker: str, side: str, reason: str = "manual close") -> Optional[dict]:
        """Manual live close routed through normal exit path."""
        price = 0.0
        try:
            m = self.client.get_market(ticker).get("market", {})
            yes_bid = float(m.get("yes_bid_dollars") or 0)
            yes_ask = float(m.get("yes_ask_dollars") or 0)
            if side == "yes":
                price = yes_bid or max(0.01, m.get("last_price", 0.5))
            else:
                no_bid = max(0.0, 1.0 - yes_ask) if yes_ask else 0.0
                price = no_bid or max(0.01, 1.0 - float(m.get("last_price", 0.5)))
        except Exception:
            price = 0.5
        sig = Signal(
            signal_type=SignalType.EXIT,
            ticker=ticker,
            side=side,
            price=float(price),
            reason=reason,
            pattern_type="manual",
        )
        return self._exit_position(sig)

    def flatten_all_positions(self, reason: str = "manual flatten all") -> dict:
        """Close every open live position and return summary."""
        closed: list[dict] = []
        errors: list[str] = []
        try:
            payload = self.client.get_positions()
            for pos in payload.get("market_positions", []):
                ticker = str(pos.get("ticker") or "")
                if not ticker:
                    continue
                for side in ("yes", "no"):
                    cnt = int(float(pos.get(f"{side}_count_fp") or 0))
                    if cnt <= 0:
                        continue
                    order = self.close_position_manually(ticker, side, reason=reason)
                    if order:
                        closed.append(
                            {
                                "ticker": ticker,
                                "side": side,
                                "order_id": order.get("order_id"),
                            }
                        )
                    else:
                        errors.append(f"failed:{ticker}:{side}")
        except Exception as exc:
            errors.append(str(exc))
        return {"ok": not errors, "closed": closed, "count": len(closed), "errors": errors}

    def get_status(self) -> dict:
        status: dict = {
            "mode": "live",
            "live_enabled": self.live_enabled,
            "orders_placed": len(self.orders_placed),
            "daily_pnl": self.daily_pnl,
            "realized_pnl": self.daily_pnl,
            "safety_halted": self._halted_until > time.time(),
            "safety_reason": self._halt_reason,
            "safety_resume_at": self._halted_until or None,
            "api_failures": self._api_failures,
            "order_failures": self._order_failures,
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
            self._sync_live_positions_to_store()
            if self.store:
                self.store.sync_bot_status(
                    mode=self._trade_mode,
                    realized_pnl=self.daily_pnl,
                    live_balance=live_balance,
                    extra={
                        "safety_halted": status["safety_halted"],
                        "safety_reason": status["safety_reason"],
                        "safety_resume_at": status["safety_resume_at"],
                        "api_failures": status["api_failures"],
                        "order_failures": status["order_failures"],
                    },
                )
        except Exception as exc:
            status["error"] = str(exc)
        return status
