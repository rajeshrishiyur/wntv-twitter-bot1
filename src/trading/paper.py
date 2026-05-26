"""Paper trading broker with simulated fills and PnL tracking."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from src.data.trading_store import TradingStore
from src.markets.scanner import infer_sport_from_ticker
from src.trading.learning_gate import LearningGate
from src.trading.risk import RiskManager
from src.strategy.signals import Signal, SignalType

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    ticker: str
    side: str  # yes | no
    count: int
    entry_price: float
    opened_at: float
    entry_signal_id: str = ""
    pattern_type: str = ""
    sport: str = ""
    # Realized PnL booked from scale-outs while this position is still open.
    # Added to the final exit's PnL when reporting the trade outcome to learning,
    # so a position that scales out at +$0.23 then trails out at +$0.28 is
    # attributed +$0.51 to its pattern (not just +$0.28).
    realized_partial_pnl: float = 0.0


@dataclass
class PaperTrade:
    trade_id: str
    ticker: str
    side: str
    action: str
    count: int
    price: float
    timestamp: float
    pnl: float = 0.0


class PaperBroker:
    """Simulate fills at current best bid/ask; track positions and PnL."""

    def __init__(
        self,
        default_count: int = 1,
        store: Optional[TradingStore] = None,
        mode: str = "paper",
        risk: Optional[RiskManager] = None,
        learning_gate: Optional[LearningGate] = None,
    ):
        self.default_count = default_count
        self.store = store
        self.mode = mode
        self.risk = risk
        self.learning_gate = learning_gate
        self.positions: dict[str, PaperPosition] = {}
        self.trades: list[PaperTrade] = []
        self.realized_pnl: float = 0.0
        self._price_lookup: dict[str, tuple[float, float]] = {}
        # WATCH-dedup fingerprint per ticker+side: avoids hundreds of identical
        # "2B forming below baseline" rows when the pattern lingers.
        self._last_watch_fingerprint: dict[str, tuple[str, str]] = {}
        # Cooldown timestamps per ticker after a losing exit — prevents the
        # bot from immediately re-buying a downtrending market that just
        # stopped it out (see Munar ping-pong issue).
        # Cooldowns are reconstructed from recent losing trades in the store
        # so they survive dashboard restarts.
        self._cooldown_until: dict[str, float] = {}
        self.cooldown_after_stop_seconds: float = 300.0  # 5 min
        # Set by handle_signal when an ENTER_LONG is rejected by any gate
        # (cooldown, learning, risk, already-in-position). The engine reads
        # this after each broker.handle_signal() call and tells the strategy
        # to roll its state back from IN_POSITION to BASELINE_SET, otherwise
        # the strategy emits phantom SCALE_OUT/EXIT signals later.
        self.last_entry_rejected: Optional[tuple[str, str]] = None
        if self.store:
            self._restore_positions_from_store()
            self._restore_cooldowns_from_store()
            self._restore_realized_pnl_from_store()

    def _restore_cooldowns_from_store(self) -> None:
        """Rebuild cooldown timestamps from recent losing trades.

        Without this, restarting the dashboard wipes the in-memory cooldown
        and the bot can immediately re-enter a market it just stopped out of.
        Looks at trades from the last `cooldown_after_stop_seconds` window and
        re-applies the cooldown for any ticker with a losing exit.
        """
        if not self.store or self.cooldown_after_stop_seconds <= 0:
            return
        try:
            cutoff = time.time() - self.cooldown_after_stop_seconds
            recent = self.store.list_trades(limit=200) or []
            for t in recent:
                if t.action != "sell" or t.pnl >= 0 or t.timestamp < cutoff:
                    continue
                until = t.timestamp + self.cooldown_after_stop_seconds
                if until > time.time():
                    existing = self._cooldown_until.get(t.ticker, 0.0)
                    if until > existing:
                        self._cooldown_until[t.ticker] = until
            if self._cooldown_until:
                logger.info(
                    "Restored %d active cooldown(s) from store: %s",
                    len(self._cooldown_until),
                    {k: f"{int(v - time.time())}s" for k, v in self._cooldown_until.items()},
                )
        except Exception as exc:
            logger.warning("Could not restore cooldowns from store: %s", exc)

    def _restore_realized_pnl_from_store(self) -> None:
        """Sum P&L from all closed trades so realized_pnl survives restarts.

        Without this, the in-memory counter starts at 0 each restart, so the
        dashboard's "Realized P&L" widget reads $0.00 even when there's a
        history of closed trades. The trade store is the source of truth —
        we just sum the sell-side pnl values.
        """
        try:
            mode_trades = self.store.list_trades(limit=10000, mode=self.mode) or []
            total = sum(t.pnl for t in mode_trades if t.action == "sell")
            self.realized_pnl = float(total)
            if mode_trades:
                logger.info(
                    "Restored realized P&L from store: %.4f across %d closed trades",
                    self.realized_pnl, sum(1 for t in mode_trades if t.action == "sell"),
                )
        except Exception as exc:
            logger.warning("Could not restore realized P&L from store: %s", exc)

    def _restore_positions_from_store(self) -> None:
        """Re-hydrate in-memory positions dict from SQLite on startup.

        Preserves pattern_type / sport / entry_signal_id across restart so that
        when this position later exits, the learning gate gets the correct
        attribution (rather than logging the outcome with an empty pattern).
        """
        try:
            for stored in (self.store.list_positions() if self.store else []):
                pos = PaperPosition(
                    ticker=stored.ticker,
                    side=stored.side,
                    count=stored.count,
                    entry_price=stored.entry_price,
                    opened_at=stored.opened_at or time.time(),
                    entry_signal_id=stored.entry_signal_id,
                    pattern_type=stored.pattern_type,
                    sport=stored.sport,
                    realized_partial_pnl=stored.realized_partial_pnl,
                )
                self.positions[stored.pos_key] = pos
            if self.positions:
                logger.info(
                    "Restored %d open position(s) from store on startup",
                    len(self.positions),
                )
        except Exception as exc:
            logger.warning("Could not restore positions from store: %s", exc)

    def update_quotes(self, ticker: str, yes_bid: float, yes_ask: float) -> None:
        self._price_lookup[ticker] = (yes_bid, yes_ask)
        self._sync_positions_to_store()

    def _realistic_stop_fill(
        self,
        ticker: str,
        side: str,
        mark_price: float,
        signal: Optional[Signal],
    ) -> float:
        """Model a realistic stop-limit fill.

        When the strategy fires an EXIT triggered by a stop level (hard stop,
        trail stop), a real stop-limit order would fill near the trigger price
        — not at the next tick's bid, which can have gapped through. We model
        this as the better of (current_bid, trigger - slippage_buffer) for YES
        sells, or (current_ask, trigger + slippage_buffer) for NO sells.

        Pure mark-price exits (manual close, ceiling) fall back to current bid.
        """
        bid = self._fill_price(ticker, side, "sell") or mark_price
        if not signal or not signal.metadata:
            return bid
        trigger = signal.metadata.get("stop")
        if trigger is None:
            return bid
        slippage = 0.02  # 2-tick slippage buffer — conservative for thin markets
        if side == "yes":
            # Trigger was above the current bid (stop fired as price fell through
            # it). Fill no worse than trigger - slippage.
            return max(bid, float(trigger) - slippage)
        # NO side: trigger was below current ask; fill no worse than trigger + slippage.
        return min(bid, float(trigger) + slippage)

    def _fill_price(self, ticker: str, side: str, action: str) -> float:
        yes_bid, yes_ask = self._price_lookup.get(ticker, (0.0, 0.0))
        if side == "yes":
            return yes_ask if action == "buy" else yes_bid
        no_bid = 1.0 - yes_ask if yes_ask else 0.0
        no_ask = 1.0 - yes_bid if yes_bid else 0.0
        return no_ask if action == "buy" else no_bid

    def _record_signal(self, signal: Signal) -> Optional[str]:
        """Persist a signal, deduping consecutive identical WATCH signals.

        WATCH signals fire every poll cycle (~15s) while a pattern is forming,
        which floods the signal log with hundreds of identical rows like
        "2B forming below baseline". We only persist a WATCH if the
        (pattern, reason) has changed since the last WATCH for that ticker+side.
        Returns None when the signal was suppressed.
        """
        if signal.signal_type == SignalType.WATCH:
            key = f"{signal.ticker}:{signal.side}"
            # Strip price-dependent details after the first "(" so dedup matches
            # across ticks. "dick rule: thin upside (price 86.0% ...)" and
            # "(price 85.5% ...)" both fingerprint as "dick rule: thin upside".
            reason_root = (signal.reason or "").split("(")[0].strip()
            fingerprint = (signal.pattern_type or "", reason_root)
            if self._last_watch_fingerprint.get(key) == fingerprint:
                return None
            self._last_watch_fingerprint[key] = fingerprint
        else:
            # Any non-WATCH event invalidates the dedup key so the next
            # WATCH after an ENTER/EXIT/SCALE_OUT logs fresh state.
            self._last_watch_fingerprint.pop(f"{signal.ticker}:{signal.side}", None)

        signal_id = str(uuid.uuid4())[:8]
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
            mode=self.mode,
        )
        return signal_id

    def handle_signal(self, signal: Signal) -> Optional[PaperTrade]:
        # WATCH / EXIT / SCALE_OUT: persist immediately and dispatch.
        # ENTER_LONG: defer persistence until ALL gates pass — otherwise blocked
        # entries appear in the signal log as if they happened (misleading) and
        # the strategy stays IN_POSITION based on a signal that never executed.
        if signal.signal_type == SignalType.WATCH:
            signal_id = self._record_signal(signal)
            if signal_id is not None:
                logger.info("WATCH (no trade): %s", signal)
            return None

        if signal.signal_type == SignalType.EXIT:
            self._record_signal(signal)
            return self._close_position(signal.ticker, signal.side, signal.price, signal)

        if signal.signal_type == SignalType.SCALE_OUT:
            self._record_signal(signal)
            fraction = float(signal.metadata.get("fraction", 0.70))
            return self._scale_out_position(
                signal.ticker, signal.side, signal.price, fraction, signal,
            )

        action = "buy"
        if signal.signal_type == SignalType.ENTER_SHORT:
            action = "buy"
            side = signal.side
        else:
            side = signal.side

        fill = self._fill_price(signal.ticker, side, action) or signal.price
        pos_key = f"{signal.ticker}:{side}"

        # Helper: log a single WATCH with the block reason and signal back to
        # the engine that this entry was rejected (so it can reset strategy state).
        def _block_entry(reason: str) -> None:
            if self.store:
                self.store.add_signal(
                    signal_id=str(uuid.uuid4())[:8],
                    ticker=signal.ticker,
                    signal_type="WATCH",
                    side=side,
                    price=signal.price,
                    reason=reason,
                    pattern_type=signal.pattern_type or "",
                    timestamp=time.time(),
                    mode=self.mode,
                )
            self.last_entry_rejected = (signal.ticker, side)

        self.last_entry_rejected = None

        if signal.signal_type == SignalType.ENTER_LONG and pos_key in self.positions:
            logger.info("Already in position for %s", pos_key)
            _block_entry("already in position")
            return None

        cooldown_until = self._cooldown_until.get(signal.ticker, 0.0)
        if signal.signal_type == SignalType.ENTER_LONG and cooldown_until > time.time():
            remaining = int(cooldown_until - time.time())
            logger.info(
                "Cooldown active on %s — %ds remaining (recent stop-loss)",
                signal.ticker, remaining,
            )
            _block_entry(f"cooldown: {remaining}s remaining after recent stop-loss")
            return None

        pattern_type = signal.pattern_type or ""
        sport = infer_sport_from_ticker(signal.ticker)
        learning_mult = 1.0
        if self.learning_gate and pattern_type:
            learn = self.learning_gate.evaluate(pattern_type, sport)
            if not learn.allowed:
                logger.warning(
                    "LEARNING BLOCK entry: %s — %s", signal.ticker, learn.reason
                )
                _block_entry(f"learning gate: {learn.reason}")
                return None
            learning_mult = learn.size_multiplier

        open_positions = [
            {"entry_price": p.entry_price, "count": p.count}
            for p in self.positions.values()
        ]
        if self.risk:
            if self.store:
                snap = self.store.snapshot()
                bal = snap.get("kalshi_balance") or snap.get("bankroll")
                if bal:
                    self.risk.update_bankroll(float(bal))
            decision = self.risk.check_entry(signal, fill, open_positions)
            if not decision.allowed:
                logger.warning("RISK BLOCK entry: %s — %s", signal.ticker, decision.reason)
                _block_entry(f"risk gate: {decision.reason}")
                return None
            order_count = decision.count
            size_mult = float(signal.metadata.get("size_multiplier", 1.0) or 1.0)
            size_mult *= learning_mult
            if size_mult > 1.0:
                cap = self.risk.max_contracts_per_order
                order_count = min(int(order_count * size_mult), cap)
            elif size_mult < 1.0:
                order_count = max(1, int(order_count * size_mult))
        else:
            order_count = max(1, int(self.default_count * learning_mult))

        # All gates passed — NOW persist the entry signal so it has a stable
        # signal_id we can attach to the position for learning attribution.
        signal_id = self._record_signal(signal)

        trade = PaperTrade(
            trade_id=str(uuid.uuid4())[:8],
            ticker=signal.ticker,
            side=side,
            action=action,
            count=order_count,
            price=fill,
            timestamp=time.time(),
        )
        self.trades.append(trade)
        self.positions[pos_key] = PaperPosition(
            ticker=signal.ticker,
            side=side,
            count=order_count,
            entry_price=fill,
            opened_at=time.time(),
            entry_signal_id=signal_id or "",
            pattern_type=pattern_type,
            sport=sport,
        )
        self._persist_trade(trade, signal)
        self._sync_positions_to_store()
        logger.info(
            "PAPER FILL: %s %s %s x%d @ %.4f",
            action,
            side,
            signal.ticker,
            order_count,
            fill,
        )
        return trade

    def _close_position(
        self,
        ticker: str,
        side: str,
        mark_price: float,
        signal: Optional[Signal] = None,
    ) -> Optional[PaperTrade]:
        pos_key = f"{ticker}:{side}"
        pos = self.positions.pop(pos_key, None)
        if not pos:
            return None

        exit_price = self._realistic_stop_fill(ticker, side, mark_price, signal)
        pnl = (exit_price - pos.entry_price) * pos.count
        self.realized_pnl += pnl
        if self.risk:
            self.risk.record_pnl(pnl)

        # Cooldown on net non-profitable trades (final exit + any scale-outs).
        # Trail-stop exits that fill at entry price net zero PnL but still
        # indicate the pattern failed — without this, the bot ping-pongs
        # immediately. But a position that scaled out for profit then trailed
        # out flat should NOT trigger cooldown — the trade was net positive.
        net_trade_pnl = pnl + pos.realized_partial_pnl
        if net_trade_pnl <= 0 and self.cooldown_after_stop_seconds > 0:
            self._cooldown_until[ticker] = time.time() + self.cooldown_after_stop_seconds
            logger.info(
                "Cooldown set on %s for %ds after non-profitable trade "
                "(net PnL=%.4f, final exit=%.4f, scale-out=%.4f)",
                ticker, int(self.cooldown_after_stop_seconds),
                net_trade_pnl, pnl, pos.realized_partial_pnl,
            )

        trade = PaperTrade(
            trade_id=str(uuid.uuid4())[:8],
            ticker=ticker,
            side=side,
            action="sell",
            count=pos.count,
            price=exit_price,
            timestamp=time.time(),
            pnl=pnl,
        )
        self.trades.append(trade)
        self._persist_trade(trade, signal)
        if self.store and pos.entry_signal_id:
            # Total trade PnL = final exit PnL + any scale-out PnL booked while
            # the position was open. This is the number that should drive
            # learning stats — otherwise scale-out winners are under-rewarded.
            total_trade_pnl = pnl + pos.realized_partial_pnl
            self.store.record_signal_outcome(
                outcome_id=str(uuid.uuid4())[:8],
                signal_id=pos.entry_signal_id,
                ticker=ticker,
                sport=pos.sport or infer_sport_from_ticker(ticker),
                pattern_type=pos.pattern_type or (signal.pattern_type if signal else "unknown"),
                entry_price=pos.entry_price,
                exit_price=exit_price,
                pnl=total_trade_pnl,
                entry_timestamp=pos.opened_at,
                exit_timestamp=trade.timestamp,
                exit_reason=signal.reason if signal else "",
            )
        if self.store:
            self.store.remove_position(pos_key)
            self.store.sync_bot_status(mode=self.mode, realized_pnl=self.realized_pnl)
        logger.info("PAPER EXIT: %s %s PnL=%.4f", side, ticker, pnl)
        return trade

    def _scale_out_position(
        self,
        ticker: str,
        side: str,
        mark_price: float,
        fraction: float,
        signal: Optional[Signal] = None,
    ) -> Optional[PaperTrade]:
        """Sell `fraction` of position contracts; keep the rest as a runner.

        For positions with qty=1 we can't split — log and skip. Otherwise we
        compute sell_count = floor(qty * fraction), clip to [1, qty-1], record
        a partial sell trade, and update the in-memory position to the runner
        quantity.
        """
        pos_key = f"{ticker}:{side}"
        pos = self.positions.get(pos_key)
        if pos is None:
            return None
        if pos.count < 2:
            logger.info(
                "Scale-out skipped on %s — qty=%d, cannot split (need >= 2 contracts)",
                pos_key, pos.count,
            )
            return None

        sell_count = max(1, min(pos.count - 1, int(pos.count * fraction)))
        runner_count = pos.count - sell_count

        exit_price = self._fill_price(ticker, side, "sell") or mark_price
        pnl = (exit_price - pos.entry_price) * sell_count
        self.realized_pnl += pnl
        if self.risk:
            self.risk.record_pnl(pnl)

        trade = PaperTrade(
            trade_id=str(uuid.uuid4())[:8],
            ticker=ticker, side=side, action="sell",
            count=sell_count, price=exit_price,
            timestamp=time.time(), pnl=pnl,
        )
        self.trades.append(trade)
        self._persist_trade(trade, signal)

        # Track partial PnL on the position so the final close can report the
        # FULL trade outcome (scale-out + final exit) to learning. Without this,
        # patterns that successfully scale out get under-attributed wins.
        pos.realized_partial_pnl += pnl
        pos.count = runner_count
        self._sync_positions_to_store()
        logger.info(
            "PAPER SCALE-OUT: sold %d/%d of %s @ %.4f, PnL=%.4f, %d runner left",
            sell_count, sell_count + runner_count, pos_key, exit_price, pnl, runner_count,
        )
        return trade

    def close_position_manually(
        self, ticker: str, side: str, reason: str = "manual close"
    ) -> Optional[PaperTrade]:
        """Close a position from outside the strategy loop (dashboard button, CLI).

        Unlike the CLI close_command this updates the broker's in-memory state
        too, so the running bot doesn't immediately resurrect the position via
        the next _sync_positions_to_store call.
        """
        pos_key = f"{ticker}:{side}"
        if pos_key not in self.positions:
            return None
        mark = self._mark_price(self.positions[pos_key]) or self.positions[pos_key].entry_price
        synthetic = Signal(
            signal_type=SignalType.EXIT,
            ticker=ticker,
            side=side,
            price=mark,
            reason=reason,
            pattern_type="manual",
        )
        trade = self._close_position(ticker, side, mark, synthetic)
        self._sync_positions_to_store()
        return trade

    def _persist_trade(self, trade: PaperTrade, signal: Optional[Signal]) -> None:
        if not self.store:
            return
        self.store.add_trade(
            trade_id=trade.trade_id,
            ticker=trade.ticker,
            side=trade.side,
            action=trade.action,
            count=trade.count,
            price=trade.price,
            pnl=trade.pnl,
            timestamp=trade.timestamp,
            mode=self.mode,
            signal_type=signal.signal_type.value if signal else "",
            reason=signal.reason if signal else "",
        )
        self.store.sync_bot_status(mode=self.mode, realized_pnl=self.realized_pnl)

    def _mark_price(self, pos: PaperPosition) -> float:
        yes_bid, yes_ask = self._price_lookup.get(pos.ticker, (0.0, 0.0))
        if pos.side == "yes":
            return yes_bid or 0.0
        return 1.0 - yes_ask if yes_ask else 0.0

    def _sync_positions_to_store(self) -> None:
        if not self.store:
            return
        seen: set[str] = set()
        for pos_key, pos in self.positions.items():
            mark = self._mark_price(pos)
            unrealized = (mark - pos.entry_price) * pos.count if mark else 0.0
            self.store.upsert_position(
                pos_key=pos_key,
                ticker=pos.ticker,
                side=pos.side,
                count=pos.count,
                entry_price=pos.entry_price,
                current_price=mark,
                unrealized_pnl=unrealized,
                opened_at=pos.opened_at,
                pattern_type=pos.pattern_type,
                sport=pos.sport,
                entry_signal_id=pos.entry_signal_id,
                realized_partial_pnl=pos.realized_partial_pnl,
            )
            seen.add(pos_key)
        for stored in self.store.list_positions():
            if stored.pos_key not in seen:
                self.store.remove_position(stored.pos_key)

    def unrealized_pnl(self) -> float:
        total = 0.0
        for pos in self.positions.values():
            mark = self._mark_price(pos)
            if mark:
                total += (mark - pos.entry_price) * pos.count
        return total

    def get_status(self) -> dict:
        return {
            "mode": "paper",
            "open_positions": [
                {
                    "ticker": p.ticker,
                    "side": p.side,
                    "count": p.count,
                    "entry_price": p.entry_price,
                    "current_price": self._mark_price(p),
                    "unrealized_pnl": (self._mark_price(p) - p.entry_price) * p.count
                    if self._mark_price(p)
                    else 0.0,
                }
                for p in self.positions.values()
            ],
            "realized_pnl": round(self.realized_pnl, 4),
            "unrealized_pnl": round(self.unrealized_pnl(), 4),
            "total_pnl": round(self.realized_pnl + self.unrealized_pnl(), 4),
            "trade_count": len(self.trades),
        }
