"""Background supervisor that monitors portfolio and suggests improvements."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

from src.data.trading_store import TradingStore


@dataclass
class Recommendation:
    severity: str
    title: str
    rationale: str
    action: str


class PortfolioSupervisor:
    """Generates periodic portfolio/risk/strategy recommendations."""

    def __init__(self, store: TradingStore, config: dict[str, Any]):
        self.store = store
        self.config = config

    def analyze(self) -> dict[str, Any]:
        snap = self.store.snapshot()
        mode = (snap.get("mode") or "paper").lower()
        bankroll = float(snap.get("kalshi_balance") or snap.get("bankroll") or 0.0)
        exposure = float(snap.get("exposure") or 0.0)
        daily_pnl = float(snap.get("daily_pnl") or self.store.today_realized_pnl(mode=mode) or 0.0)
        loss_cap = float(snap.get("max_daily_loss_usd") or 0.0)
        open_positions = int(snap.get("open_positions") or 0)
        live_halted = bool(snap.get("live_safety_halted"))
        api_failures = int(snap.get("live_api_failures") or 0)
        order_failures = int(snap.get("live_order_failures") or 0)

        recs: list[Recommendation] = []

        if live_halted:
            recs.append(
                Recommendation(
                    severity="critical",
                    title="Live safety is halted",
                    rationale=snap.get("live_safety_reason") or "Risk/safety guard is active.",
                    action="Keep entries blocked; investigate cause and resume only after 2 clean cycles.",
                )
            )

        if bankroll > 0 and exposure / max(bankroll, 0.01) > 0.45:
            recs.append(
                Recommendation(
                    severity="high",
                    title="Exposure concentration too high",
                    rationale=f"Exposure ${exposure:.2f} exceeds 45% of bankroll ${bankroll:.2f}.",
                    action="Lower `risk.max_total_exposure_usd` and reduce `trading.default_order_count` by 20-30%.",
                )
            )

        if loss_cap > 0 and daily_pnl <= -0.5 * loss_cap:
            recs.append(
                Recommendation(
                    severity="high",
                    title="Drawdown acceleration detected",
                    rationale=f"Daily PnL {daily_pnl:.2f} is below 50% of daily loss cap {loss_cap:.2f}.",
                    action="Raise `learning.min_prob_profitable` by +0.03 and require confidence tier A.",
                )
            )

        if api_failures > 0 or order_failures > 0:
            recs.append(
                Recommendation(
                    severity="medium",
                    title="Execution reliability degraded",
                    rationale=f"API failures={api_failures}, order failures={order_failures}.",
                    action="Increase `automation.max_quote_age_seconds` strictness and reduce trade frequency temporarily.",
                )
            )

        pattern_stats = self.store.get_pattern_stats(min_samples=8)
        weak = [p for p in pattern_stats if p.get("win_rate", 0) < 0.45 and p.get("trades", 0) >= 12]
        weak = sorted(weak, key=lambda p: p.get("win_rate", 1.0))[:3]
        if weak:
            names = ", ".join(f"{p['pattern_type']}({p['win_rate']:.0%})" for p in weak)
            recs.append(
                Recommendation(
                    severity="medium",
                    title="Weak patterns identified",
                    rationale=f"Low win-rate patterns: {names}.",
                    action="Apply skip/penalty to these patterns for next session and keep only probe-size entries.",
                )
            )

        if open_positions == 0 and not recs:
            recs.append(
                Recommendation(
                    severity="info",
                    title="System stable",
                    rationale="No immediate risk anomalies detected in latest cycle.",
                    action="Continue monitoring and keep current policy until more outcomes accumulate.",
                )
            )

        payload = {
            "timestamp": time.time(),
            "mode": mode,
            "bankroll": bankroll,
            "exposure": exposure,
            "daily_pnl": daily_pnl,
            "open_positions": open_positions,
            "recommendations": [asdict(r) for r in recs],
        }
        self.store.set_state("supervisor_last_run", str(payload["timestamp"]))
        self.store.set_state("supervisor_payload", json.dumps(payload))
        return payload

