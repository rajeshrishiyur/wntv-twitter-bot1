"""Append-only JSON-lines log of System 2 fair-value observations.

Each tick the engine computes ``fair_p`` for a totals strike, we append a
record to ``data/totals_observations.jsonl``. After the games settle, an
offline calibration script joins these observations against the settled
outcomes to:

  * Validate empirical ``P(bucket | fair_p band)`` against predictions
    (well-calibrated model -> these match).
  * Fit ``sigma_per_min`` (the per-minute residual standard deviation) so
    the bucket probabilities are tight enough to find edge but not so loose
    that sigma overwhelms small mispricings.
  * Tune the NBA garbage-time / clutch / 2nd-half-lift factors against any
    systematic residual.

The file is line-delimited JSON so it's pandas/`jq` friendly and atomic
across crashes — partial writes are simply dropped on the floor without
corrupting earlier records.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class TotalsObservationLogger:
    """Thread-safe append-only logger for fair-value snapshots.

    Pass ``path=None`` (or set ``enabled=False``) to make this a no-op so
    callers can integrate without a config switch.
    """

    path: Optional[str] = None
    enabled: bool = True

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        if not self.enabled or not self.path:
            return
        record = {"ts": time.time(), **record}
        try:
            line = json.dumps(record, default=_json_default)
        except (TypeError, ValueError) as exc:
            logger.debug("Could not serialize totals observation: %s", exc)
            return
        with self._lock:
            try:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                logger.warning("Failed to append totals observation: %s", exc)

    def __bool__(self) -> bool:
        return bool(self.enabled and self.path)


def _json_default(value: Any) -> Any:
    """Serialize types JSON's default codec doesn't know about."""
    if isinstance(value, float) and (value == float("inf") or value == float("-inf")):
        return None  # JSON has no infinity literal; downstream treats null as ±inf
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def build_observation_record(
    *,
    market: Any,  # QualifiedMarket — typed as Any to avoid an import cycle
    game_state: Any,  # NBAGameState
    fair_value: Any,  # FairValueResult
    edge_yes: float,
    edge_no: float,
) -> dict[str, Any]:
    """Build the dict-record written to the observations log."""
    return {
        "ticker": market.ticker,
        "event_ticker": market.event_ticker,
        "strike": market.totals_strike,
        "bucket_low": _scrub_inf(fair_value.bucket_low),
        "bucket_high": _scrub_inf(fair_value.bucket_high),
        "fair_p": fair_value.fair_p,
        "expected_finish": fair_value.expected_finish,
        "sigma": fair_value.sigma,
        "pace_adj": fair_value.pace_adj,
        "yes_bid": market.yes_bid,
        "yes_ask": market.yes_ask,
        "no_ask": max(0.0, 1.0 - market.yes_bid) if market.yes_bid > 0 else None,
        "edge_yes": edge_yes,
        "edge_no": edge_no,
        "game": {
            "id": game_state.game_id,
            "home": game_state.home_tricode,
            "away": game_state.away_tricode,
            "home_score": game_state.home_score,
            "away_score": game_state.away_score,
            "total_score": game_state.total_score,
            "period": game_state.period,
            "clock_remaining": game_state.clock_seconds_remaining,
            "elapsed_total": game_state.seconds_elapsed_total,
            "remaining_total": game_state.seconds_remaining_total,
            "pace_per_min": game_state.pace_per_min,
            "status": game_state.status,
            "source": game_state.source,
        },
    }


def _scrub_inf(value: float) -> Optional[float]:
    if value == float("inf") or value == float("-inf"):
        return None
    return float(value)
