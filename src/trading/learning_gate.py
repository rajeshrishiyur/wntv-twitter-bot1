"""Learning gate — auto-skip losing patterns, boost strong ones from trade history."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from src.data.trading_store import TradingStore
from src.math.edge import evaluate_bayesian_edge

logger = logging.getLogger(__name__)


@dataclass
class LearningDecision:
    allowed: bool
    size_multiplier: float = 1.0
    win_rate: float = 0.0
    samples: int = 0
    avg_pnl: float = 0.0
    total_pnl: float = 0.0
    reason: str = ""
    posterior_pi: float = 0.0
    prob_profitable: float = 0.0
    kelly_fraction: float = 0.0
    confidence_tier: str = "B"


@dataclass
class LearningGate:
    """
    Consults `signal_outcomes` to auto-skip patterns that historically lose
    and slightly boost size for patterns that historically win.

    Rules (after enough closed trades for pattern x sport):
    - avg_pnl < skip_avg_pnl (>= min_samples)              -> block entry
    - win_rate < skip_threshold AND avg_pnl <= 0           -> block (redundant safety)
    - win_rate >= boost_threshold AND avg_pnl > 0          -> boost size
    - fewer than min_samples                               -> probe size
    """

    store: Optional[TradingStore] = None
    enabled: bool = True
    min_samples: int = 10
    min_boost_samples: int = 30
    skip_threshold: float = 0.40
    skip_avg_pnl: float = 0.0
    boost_threshold: float = 0.60
    boost_avg_pnl: float = 0.0
    boost_multiplier: float = 1.25
    max_size_multiplier: float = 1.5
    probe_multiplier: float = 0.5
    bayesian: bool = False
    prior_alpha: float = 2.0
    prior_beta: float = 2.0
    min_prob_profitable: float = 0.55
    min_kelly: float = 0.01
    fractional_kelly: float = 0.25
    reference_risk_fraction: float = 0.08
    min_confidence_tier: str = "B"

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        store: Optional[TradingStore] = None,
    ) -> "LearningGate":
        cfg = config.get("learning", {}) if config else {}
        return cls(
            store=store,
            enabled=bool(cfg.get("enabled", True)),
            min_samples=int(cfg.get("min_samples", 10)),
            min_boost_samples=int(cfg.get("min_boost_samples", 30)),
            skip_threshold=float(cfg.get("skip_threshold", 0.40)),
            skip_avg_pnl=float(cfg.get("skip_avg_pnl", 0.0)),
            boost_threshold=float(cfg.get("boost_threshold", 0.60)),
            boost_avg_pnl=float(cfg.get("boost_avg_pnl", 0.0)),
            boost_multiplier=float(cfg.get("boost_multiplier", 1.25)),
            max_size_multiplier=float(cfg.get("max_size_multiplier", 1.5)),
            probe_multiplier=float(cfg.get("probe_multiplier", 0.5)),
            bayesian=bool(cfg.get("bayesian", False)),
            prior_alpha=float(cfg.get("prior_alpha", 2.0)),
            prior_beta=float(cfg.get("prior_beta", 2.0)),
            min_prob_profitable=float(cfg.get("min_prob_profitable", 0.55)),
            min_kelly=float(cfg.get("min_kelly", 0.01)),
            fractional_kelly=float(cfg.get("fractional_kelly", 0.25)),
            reference_risk_fraction=float(cfg.get("reference_risk_fraction", 0.08)),
            min_confidence_tier=str(cfg.get("min_confidence_tier", "B")).upper(),
        )

    def evaluate(
        self,
        pattern_type: str,
        sport: str = "",
        entry_price: float = 0.0,
    ) -> LearningDecision:
        if not self.enabled or not self.store or not pattern_type:
            return LearningDecision(True, 1.0, 0.0, 0, 0.0, 0.0, "Learning gate inactive")

        try:
            outcomes = self.store.list_signal_outcomes(
                limit=500, pattern_type=pattern_type, sport=sport or None
            )
        except Exception as exc:
            logger.warning("Learning gate query failed: %s", exc)
            return LearningDecision(True, 1.0, 0.0, 0, 0.0, 0.0, "Query failed - allowing")

        n = len(outcomes)
        pnls = [o.pnl for o in outcomes]

        if self.bayesian and entry_price > 0:
            edge = evaluate_bayesian_edge(
                pnls,
                entry_price,
                alpha0=self.prior_alpha,
                beta0=self.prior_beta,
                min_samples=self.min_samples,
                min_prob_profitable=self.min_prob_profitable,
                min_kelly=self.min_kelly,
                fractional_kelly=self.fractional_kelly,
                reference_risk_fraction=self.reference_risk_fraction,
                min_mult=0.5,
                max_mult=self.max_size_multiplier,
                probe_multiplier=self.probe_multiplier,
            )
            win_rate = edge.wins / n if n else 0.0
            tier = "B"
            if edge.prob_profitable >= 0.75 and edge.kelly_fraction >= 0.05:
                tier = "A+"
            elif edge.prob_profitable >= 0.65 and edge.kelly_fraction >= 0.02:
                tier = "A"
            rank = {"B": 0, "A": 1, "A+": 2}
            min_tier = self.min_confidence_tier if self.min_confidence_tier in rank else "B"
            if edge.allowed and rank.get(tier, 0) < rank[min_tier]:
                edge = edge.__class__(
                    samples=edge.samples,
                    wins=edge.wins,
                    losses=edge.losses,
                    avg_pnl=edge.avg_pnl,
                    total_pnl=edge.total_pnl,
                    posterior_pi=edge.posterior_pi,
                    prob_profitable=edge.prob_profitable,
                    kelly_fraction=edge.kelly_fraction,
                    size_multiplier=0.0,
                    allowed=False,
                    reason=(
                        f"BAYES SKIP: confidence tier {tier} below minimum {min_tier} "
                        f"(P={edge.prob_profitable:.0%}, Kelly={edge.kelly_fraction:.1%})"
                    ),
                )
            return LearningDecision(
                allowed=edge.allowed,
                size_multiplier=edge.size_multiplier if edge.allowed else 0.0,
                win_rate=win_rate,
                samples=edge.samples,
                avg_pnl=edge.avg_pnl,
                total_pnl=edge.total_pnl,
                reason=edge.reason,
                posterior_pi=edge.posterior_pi,
                prob_profitable=edge.prob_profitable,
                kelly_fraction=edge.kelly_fraction,
                confidence_tier=tier,
            )

        if n < self.min_samples:
            probe = min(self.probe_multiplier, self.max_size_multiplier)
            return LearningDecision(
                True,
                probe,
                0.0,
                n,
                0.0,
                0.0,
                (
                    f"PROBE: {pattern_type}/{sport or 'any'} only {n}/{self.min_samples} "
                    f"samples — size x{probe}"
                ),
            )

        wins = sum(1 for o in outcomes if o.outcome == "win")
        win_rate = wins / n
        total_pnl = sum(o.pnl for o in outcomes)
        avg_pnl = total_pnl / n

        # Primary skip: negative expectancy (avg P&L per trade)
        if avg_pnl < self.skip_avg_pnl:
            return LearningDecision(
                False,
                0.0,
                win_rate,
                n,
                avg_pnl,
                total_pnl,
                (
                    f"AUTO-SKIP: {pattern_type}/{sport or 'any'} negative expectancy "
                    f"(avg P&L ${avg_pnl:.4f}, total ${total_pnl:.2f}) after {n} trades"
                ),
            )

        # Secondary skip: low win rate with no edge
        if win_rate < self.skip_threshold and avg_pnl <= 0:
            return LearningDecision(
                False,
                0.0,
                win_rate,
                n,
                avg_pnl,
                total_pnl,
                (
                    f"AUTO-SKIP: {pattern_type}/{sport or 'any'} win rate "
                    f"{win_rate:.1%} below {self.skip_threshold:.0%} after {n} trades"
                ),
            )

        if (
            n >= self.min_boost_samples
            and win_rate >= self.boost_threshold
            and avg_pnl > self.boost_avg_pnl
        ):
            mult = min(self.boost_multiplier, self.max_size_multiplier)
            return LearningDecision(
                True,
                mult,
                win_rate,
                n,
                avg_pnl,
                total_pnl,
                (
                    f"BOOST: {pattern_type}/{sport or 'any'} win rate "
                    f"{win_rate:.1%}, avg P&L ${avg_pnl:.4f} -> size x{mult}"
                ),
            )

        return LearningDecision(
            True,
            1.0,
            win_rate,
            n,
            avg_pnl,
            total_pnl,
            (
                f"Neutral: {pattern_type}/{sport or 'any'} win rate {win_rate:.1%}, "
                f"avg P&L ${avg_pnl:.4f}"
            ),
        )

    def thresholds(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_samples": self.min_samples,
            "min_boost_samples": self.min_boost_samples,
            "skip_threshold": self.skip_threshold,
            "skip_avg_pnl": self.skip_avg_pnl,
            "boost_threshold": self.boost_threshold,
            "boost_avg_pnl": self.boost_avg_pnl,
            "boost_multiplier": self.boost_multiplier,
            "max_size_multiplier": self.max_size_multiplier,
            "probe_multiplier": self.probe_multiplier,
        }
