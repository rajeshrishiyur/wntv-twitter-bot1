"""Position sizing and risk limits — shared by paper and live brokers."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from src.strategy.signals import Signal, SignalType

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    allowed: bool
    count: int = 0
    reason: str = ""


@dataclass
class RiskManager:
    """
    Enforces:
    - Position size as % of bankroll (never all-in on one bet)
    - Max contracts per order
    - Max open positions
    - Max daily loss halt
    - Max total exposure (capital at risk)
    - Entry slippage guard (limit-style entry)
    - Hard stop-loss % from entry (checked each tick)
    """

    bankroll_usd: float = 1000.0
    max_risk_per_trade_pct: float = 2.0
    max_contracts_per_order: int = 5
    max_open_positions: int = 3
    max_daily_loss_usd: float = 50.0
    max_total_exposure_usd: float = 200.0
    stop_loss_pct: float = 0.08
    max_entry_slippage_pct: float = 0.02
    min_account_reserve_pct: float = 20.0
    _day: str = field(default_factory=lambda: time.strftime("%Y-%m-%d"))
    daily_pnl: float = 0.0

    @classmethod
    def from_config(cls, config: dict, bankroll_usd: float) -> RiskManager:
        risk = config.get("risk", {})
        trading = config.get("trading", {})
        return cls(
            bankroll_usd=bankroll_usd,
            max_risk_per_trade_pct=float(
                os.getenv("MAX_RISK_PER_TRADE_PCT", risk.get("max_risk_per_trade_pct", 2.0))
            ),
            max_contracts_per_order=int(
                os.getenv("MAX_POSITION_SIZE", risk.get("max_contracts_per_order", trading.get("max_position_size", 5)))
            ),
            max_open_positions=int(risk.get("max_open_positions", 3)),
            max_daily_loss_usd=float(
                os.getenv("MAX_DAILY_LOSS", risk.get("max_daily_loss_usd", trading.get("max_daily_loss", 50.0)))
            ),
            max_total_exposure_usd=float(risk.get("max_total_exposure_usd", 200.0)),
            stop_loss_pct=float(risk.get("stop_loss_pct", 0.08)),
            max_entry_slippage_pct=float(risk.get("max_entry_slippage_pct", 0.02)),
            min_account_reserve_pct=float(risk.get("min_account_reserve_pct", 20.0)),
        )

    def update_bankroll(self, bankroll_usd: float) -> None:
        if bankroll_usd > 0:
            self.bankroll_usd = bankroll_usd

    def record_pnl(self, pnl: float) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self.daily_pnl = 0.0
        self.daily_pnl += pnl

    def trading_halted(self) -> bool:
        today = time.strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self.daily_pnl = 0.0
        return self.daily_pnl <= -self.max_daily_loss_usd

    def current_exposure_usd(self, open_positions: list[dict]) -> float:
        total = 0.0
        for pos in open_positions:
            entry = float(pos.get("entry_price", 0) or 0)
            count = int(pos.get("count", 0) or 0)
            total += entry * count
        return total

    def size_order(
        self,
        entry_price: float,
        open_positions: list[dict],
    ) -> RiskDecision:
        if entry_price <= 0:
            return RiskDecision(False, reason="Invalid entry price")

        if self.trading_halted():
            return RiskDecision(
                False,
                reason=f"Daily loss limit hit (-${self.max_daily_loss_usd:.0f})",
            )

        if len(open_positions) >= self.max_open_positions:
            return RiskDecision(
                False,
                reason=f"Max open positions ({self.max_open_positions}) reached",
            )

        exposure = self.current_exposure_usd(open_positions)
        if exposure >= self.max_total_exposure_usd:
            return RiskDecision(
                False,
                reason=f"Max exposure ${self.max_total_exposure_usd:.0f} reached",
            )

        usable = self.bankroll_usd * (1 - self.min_account_reserve_pct / 100.0)
        risk_budget = usable * (self.max_risk_per_trade_pct / 100.0)
        if risk_budget <= 0:
            return RiskDecision(False, reason="Insufficient bankroll after reserve")

        # Each contract costs ~entry_price dollars (max loss = entry if goes to 0)
        by_risk = int(risk_budget / entry_price)
        by_exposure = int((self.max_total_exposure_usd - exposure) / entry_price)
        count = min(by_risk, by_exposure, self.max_contracts_per_order)
        count = max(count, 0)

        if count < 1:
            return RiskDecision(
                False,
                reason="Order size below 1 contract after risk caps",
            )

        return RiskDecision(True, count=count, reason=f"Sized {count} contracts")

    def check_entry(
        self,
        signal: Signal,
        fill_price: float,
        open_positions: list[dict],
    ) -> RiskDecision:
        if signal.signal_type not in (SignalType.ENTER_LONG, SignalType.ENTER_SHORT):
            return RiskDecision(True, count=1)

        if signal.price > 0 and fill_price > 0:
            slippage = (fill_price - signal.price) / signal.price
            if slippage > self.max_entry_slippage_pct:
                return RiskDecision(
                    False,
                    reason=(
                        f"Entry slippage {slippage:.1%} exceeds "
                        f"{self.max_entry_slippage_pct:.1%} limit"
                    ),
                )

        return self.size_order(fill_price, open_positions)

    def check_hard_stop(
        self,
        entry_price: float,
        current_price: float,
        side: str,
    ) -> bool:
        """True if hard stop-loss triggered."""
        if entry_price <= 0 or current_price <= 0:
            return False
        if side == "yes":
            loss_pct = (entry_price - current_price) / entry_price
        else:
            loss_pct = (current_price - entry_price) / entry_price
        return loss_pct >= self.stop_loss_pct
