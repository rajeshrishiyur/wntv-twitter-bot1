"""Learning gate — auto-skip losing patterns, boost strong ones from trade history."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from src.data.trading_store import TradingStore

logger = logging.getLogger(__name__)


@dataclass
class LearningDecision:
    allowed: bool
    size_multiplier: float = 1.0
    win_rate: float = 0.0
    samples: int = 0
    reason: str = ""


@dataclass
class LearningGate:
    """
    Consults `signal_outcomes` to auto-skip patterns that historically lose
    and slightly boost size for patterns that historically win.

    Rules (after at least `min_samples` closed trades for pattern x sport):
    - win_rate < skip_threshold       -> block entry (log + skip)
    - win_rate >= boost_threshold     -> size_multiplier = boost_multiplier (capped)
    - otherwise                       -> size_multiplier = 1.0
    """

    store: Optional[TradingStore] = None
    enabled: bool = True
    min_samples: int = 10
    skip_threshold: float = 0.40
    boost_threshold: float = 0.60
    boost_multiplier: float = 1.25
    max_size_multiplier: float = 1.5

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
            skip_threshold=float(cfg.get("skip_threshold", 0.40)),
            boost_threshold=float(cfg.get("boost_threshold", 0.60)),
            boost_multiplier=float(cfg.get("boost_multiplier", 1.25)),
            max_size_multiplier=float(cfg.get("max_size_multiplier", 1.5)),
        )

    def evaluate(self, pattern_type: str, sport: str = "") -> LearningDecision:
        if not self.enabled or not self.store or not pattern_type:
            return LearningDecision(True, 1.0, 0.0, 0, "Learning gate inactive")

        try:
            outcomes = self.store.list_signal_outcomes(
                limit=500, pattern_type=pattern_type, sport=sport or None
            )
        except Exception as exc:
            logger.warning("Learning gate query failed: %s", exc)
            return LearningDecision(True, 1.0, 0.0, 0, "Query failed - allowing")

        n = len(outcomes)
        if n < self.min_samples:
            return LearningDecision(
                True,
                1.0,
                0.0,
                n,
                f"Only {n}/{self.min_samples} samples - allowing",
            )

        wins = sum(1 for o in outcomes if o.outcome == "win")
        win_rate = wins / n

        if win_rate < self.skip_threshold:
            return LearningDecision(
                False,
                0.0,
                win_rate,
                n,
                (
                    f"AUTO-SKIP: {pattern_type}/{sport or 'any'} win rate "
                    f"{win_rate:.1%} below {self.skip_threshold:.0%} after {n} trades"
                ),
            )

        if win_rate >= self.boost_threshold:
            mult = min(self.boost_multiplier, self.max_size_multiplier)
            return LearningDecision(
                True,
                mult,
                win_rate,
                n,
                (
                    f"BOOST: {pattern_type}/{sport or 'any'} win rate "
                    f"{win_rate:.1%} -> size x{mult}"
                ),
            )

        return LearningDecision(
            True,
            1.0,
            win_rate,
            n,
            f"Neutral: {pattern_type}/{sport or 'any'} win rate {win_rate:.1%}",
        )

    def thresholds(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_samples": self.min_samples,
            "skip_threshold": self.skip_threshold,
            "boost_threshold": self.boost_threshold,
            "boost_multiplier": self.boost_multiplier,
            "max_size_multiplier": self.max_size_multiplier,
        }
