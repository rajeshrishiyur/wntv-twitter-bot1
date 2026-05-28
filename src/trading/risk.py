"""Position sizing and risk limits — shared by paper and live brokers."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.strategy.signals import Signal, SignalType

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    allowed: bool
    count: int = 0
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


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
    max_risk_per_trade_pct: float = 8.0
    max_contracts_per_order: int = 100
    max_open_positions: int = 3
    max_daily_loss_usd: float = 100.0
    max_total_exposure_usd: float = 300.0
    stop_loss_pct: float = 0.10
    max_entry_slippage_pct: float = 0.03
    max_spread_pct: float = 0.10
    min_account_reserve_pct: float = 20.0
    min_cash_reserve_usd: float = 5.0
    min_balance_to_trade_usd: float = 12.0
    max_single_trade_loss_usd: float = 3.0
    daily_profit_target_usd: float = 50.0
    daily_stop_win_usd: float = 200.0
    max_trades_per_game: int = 3
    weekly_max_drawdown_usd: float = 7.0
    weekly_max_drawdown_pct: float = 0.35
    max_consecutive_losses: int = 4
    low_equity_max_risk_pct: float = 3.0
    medium_equity_max_risk_pct: float = 5.0
    low_equity_cutoff_usd: float = 20.0
    medium_equity_cutoff_usd: float = 50.0
    _day: str = field(default_factory=lambda: time.strftime("%Y-%m-%d"))
    _week: str = field(default_factory=lambda: time.strftime("%G-W%V"))
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    consecutive_losses: int = 0
    week_start_bankroll_usd: float = 0.0
    peak_bankroll_week_usd: float = 0.0
    halt_reason: str = ""

    @classmethod
    def from_config(cls, config: dict, bankroll_usd: float) -> RiskManager:
        risk = config.get("risk", {})
        trading = config.get("trading", {})
        mgr = cls(
            bankroll_usd=bankroll_usd,
            max_risk_per_trade_pct=float(
                os.getenv("MAX_RISK_PER_TRADE_PCT", risk.get("max_risk_per_trade_pct", 2.0))
            ),
            max_contracts_per_order=int(
                os.getenv("MAX_POSITION_SIZE", risk.get("max_contracts_per_order", trading.get("max_position_size", 5)))
            ),
            max_open_positions=int(risk.get("max_open_positions", 3)),
            max_daily_loss_usd=float(
                os.getenv("MAX_DAILY_LOSS", risk.get("max_daily_loss_usd", trading.get("max_daily_loss", 500.0)))
            ),
            max_total_exposure_usd=float(risk.get("max_total_exposure_usd", 800.0)),
            stop_loss_pct=float(risk.get("stop_loss_pct", 0.15)),
            max_entry_slippage_pct=float(risk.get("max_entry_slippage_pct", 0.05)),
            max_spread_pct=float(risk.get("max_spread_pct", 0.10)),
            min_account_reserve_pct=float(risk.get("min_account_reserve_pct", 10.0)),
            min_cash_reserve_usd=float(risk.get("min_cash_reserve_usd", 5.0)),
            min_balance_to_trade_usd=float(risk.get("min_balance_to_trade_usd", 12.0)),
            max_single_trade_loss_usd=float(risk.get("max_single_trade_loss_usd", 3.0)),
            daily_profit_target_usd=float(
                os.getenv(
                    "DAILY_PROFIT_TARGET_USD",
                    risk.get(
                        "daily_profit_target_usd",
                        trading.get("daily_profit_target_usd", 50.0),
                    ),
                )
            ),
            daily_stop_win_usd=float(risk.get("daily_stop_win_usd", 200.0)),
            max_trades_per_game=int(risk.get("max_trades_per_game", 3)),
            weekly_max_drawdown_usd=float(risk.get("weekly_max_drawdown_usd", 7.0)),
            weekly_max_drawdown_pct=float(risk.get("weekly_max_drawdown_pct", 0.35)),
            max_consecutive_losses=int(risk.get("max_consecutive_losses", 4)),
            low_equity_max_risk_pct=float(risk.get("low_equity_max_risk_pct", 3.0)),
            medium_equity_max_risk_pct=float(risk.get("medium_equity_max_risk_pct", 5.0)),
            low_equity_cutoff_usd=float(risk.get("low_equity_cutoff_usd", 20.0)),
            medium_equity_cutoff_usd=float(risk.get("medium_equity_cutoff_usd", 50.0)),
        )
        mgr.week_start_bankroll_usd = bankroll_usd
        mgr.peak_bankroll_week_usd = bankroll_usd
        return mgr

    def update_bankroll(self, bankroll_usd: float) -> None:
        if bankroll_usd > 0:
            self.bankroll_usd = bankroll_usd
            self._roll_periods()
            if self.week_start_bankroll_usd <= 0:
                self.week_start_bankroll_usd = bankroll_usd
            self.peak_bankroll_week_usd = max(self.peak_bankroll_week_usd, bankroll_usd)

    def record_pnl(self, pnl: float) -> None:
        self._roll_periods()
        self.daily_pnl += pnl
        self.weekly_pnl += pnl
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

    def _roll_periods(self) -> None:
        today = time.strftime("%Y-%m-%d")
        week = time.strftime("%G-W%V")
        if today != self._day:
            self._day = today
            self.daily_pnl = 0.0
            self.consecutive_losses = 0
        if week != self._week:
            self._week = week
            self.weekly_pnl = 0.0
            self.week_start_bankroll_usd = max(self.bankroll_usd, 0.0)
            self.peak_bankroll_week_usd = max(self.bankroll_usd, 0.0)
            self.halt_reason = ""

    def _effective_risk_pct(self) -> float:
        if self.bankroll_usd <= self.low_equity_cutoff_usd:
            return min(self.max_risk_per_trade_pct, self.low_equity_max_risk_pct)
        if self.bankroll_usd <= self.medium_equity_cutoff_usd:
            return min(self.max_risk_per_trade_pct, self.medium_equity_max_risk_pct)
        return self.max_risk_per_trade_pct

    def _weekly_drawdown(self) -> float:
        peak = max(self.peak_bankroll_week_usd, self.bankroll_usd, 0.0)
        return max(0.0, peak - self.bankroll_usd)

    def _blocked(self, reason: str) -> RiskDecision:
        self.halt_reason = reason
        return RiskDecision(False, reason=reason)

    def trading_halted(self) -> bool:
        self._roll_periods()
        if self.bankroll_usd <= self.min_cash_reserve_usd:
            self.halt_reason = (
                f"Capital floor hit (${self.bankroll_usd:.2f} <= ${self.min_cash_reserve_usd:.2f})"
            )
            return True
        if self.daily_pnl <= -self.max_daily_loss_usd:
            self.halt_reason = f"Daily loss limit reached (${self.daily_pnl:.2f})"
            return True
        if self.daily_pnl >= self.daily_stop_win_usd:
            self.halt_reason = f"Daily stop-win reached (${self.daily_pnl:.2f})"
            return True
        weekly_dd = self._weekly_drawdown()
        if weekly_dd >= self.weekly_max_drawdown_usd:
            self.halt_reason = (
                f"Weekly drawdown ${weekly_dd:.2f} >= ${self.weekly_max_drawdown_usd:.2f}"
            )
            return True
        base = max(self.peak_bankroll_week_usd, self.week_start_bankroll_usd, 1.0)
        if weekly_dd / base >= self.weekly_max_drawdown_pct:
            self.halt_reason = (
                f"Weekly drawdown {weekly_dd/base:.1%} >= {self.weekly_max_drawdown_pct:.1%}"
            )
            return True
        if self.consecutive_losses >= self.max_consecutive_losses:
            self.halt_reason = (
                f"Consecutive losses limit reached ({self.consecutive_losses})"
            )
            return True
        self.halt_reason = ""
        return False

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
            return self._blocked(self.halt_reason or "Trading halted by risk guard")

        if self.bankroll_usd < self.min_balance_to_trade_usd:
            return self._blocked(
                f"Balance too low to trade (${self.bankroll_usd:.2f} < ${self.min_balance_to_trade_usd:.2f})"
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

        pct_reserve = self.bankroll_usd * (self.min_account_reserve_pct / 100.0)
        usable = self.bankroll_usd - max(self.min_cash_reserve_usd, pct_reserve)
        risk_budget = usable * (self._effective_risk_pct() / 100.0)
        risk_budget = min(risk_budget, self.max_single_trade_loss_usd)
        if risk_budget <= 0:
            return RiskDecision(False, reason="Insufficient bankroll after reserve")

        # Each contract costs ~entry_price dollars (max loss = entry if goes to 0)
        by_risk = int(risk_budget / entry_price)
        by_exposure = int((self.max_total_exposure_usd - exposure) / entry_price)
        count = min(by_risk, by_exposure, self.max_contracts_per_order)
        count = max(count, 0)

        if self.bankroll_usd <= self.low_equity_cutoff_usd:
            count = min(count, 1)

        if count < 1:
            return RiskDecision(
                False,
                reason="Order size below 1 contract after risk caps",
            )

        return RiskDecision(
            True,
            count=count,
            reason=f"Sized {count} contracts",
            meta={
                "risk_budget_usd": round(risk_budget, 4),
                "effective_risk_pct": round(self._effective_risk_pct(), 3),
                "bankroll_usd": round(self.bankroll_usd, 2),
            },
        )

    def check_market_quality(
        self,
        *,
        yes_bid: float,
        yes_ask: float,
        quote_age_seconds: Optional[float] = None,
        max_quote_age_seconds: float = 25.0,
    ) -> RiskDecision:
        if yes_bid <= 0 or yes_ask <= 0:
            return self._blocked("Missing live bid/ask quote")
        if yes_ask <= yes_bid:
            return self._blocked("Invalid market quote spread")
        mid = (yes_bid + yes_ask) / 2.0
        if mid <= 0:
            return self._blocked("Invalid quote midpoint")
        spread = yes_ask - yes_bid
        spread_pct = spread / mid
        if spread_pct > self.max_spread_pct:
            return self._blocked(
                f"Spread {spread_pct:.1%} exceeds {self.max_spread_pct:.1%}"
            )
        if quote_age_seconds is not None and quote_age_seconds > max_quote_age_seconds:
            return self._blocked(
                f"Quote age {quote_age_seconds:.1f}s exceeds {max_quote_age_seconds:.0f}s"
            )
        return RiskDecision(True, count=1, reason="Quote quality OK")

    def check_entry(
        self,
        signal: Signal,
        fill_price: float,
        open_positions: list[dict],
    ) -> RiskDecision:
        if self.trading_halted():
            return self._blocked(self.halt_reason or "Trading halted by risk guard")

        if self.daily_pnl >= self.daily_profit_target_usd:
            return RiskDecision(False, reason=f"Daily profit target reached (${self.daily_pnl:.2f})")
            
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
