"""Baseline price capture at game start."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BaselineRecord:
    ticker: str
    side: str
    baseline_price: float
    set_at: float
    market_title: str = ""


class BaselineTracker:
    """Record initial YES/NO reference prices when a market becomes active."""

    def __init__(self):
        self._baselines: dict[str, BaselineRecord] = {}

    def _key(self, ticker: str, side: str) -> str:
        return f"{ticker}:{side}"

    def set_baseline(
        self,
        ticker: str,
        side: str,
        price: float,
        market_title: str = "",
        force: bool = False,
    ) -> BaselineRecord:
        key = self._key(ticker, side)
        if key in self._baselines and not force:
            return self._baselines[key]
        record = BaselineRecord(
            ticker=ticker,
            side=side,
            baseline_price=price,
            set_at=time.time(),
            market_title=market_title,
        )
        self._baselines[key] = record
        return record

    def get(self, ticker: str, side: str) -> Optional[BaselineRecord]:
        return self._baselines.get(self._key(ticker, side))

    def all_records(self) -> list[BaselineRecord]:
        return list(self._baselines.values())

    def ensure_from_price(
        self,
        ticker: str,
        side: str,
        price: float,
        market_title: str = "",
    ) -> BaselineRecord:
        """Set baseline on first observation if not already set."""
        existing = self.get(ticker, side)
        if existing:
            return existing
        return self.set_baseline(ticker, side, price, market_title)


def pct_vs_baseline(current: float, baseline: float) -> float:
    """Percent change from baseline (e.g. +2.5 = 2.5% above baseline)."""
    if baseline <= 0:
        return 0.0
    return ((current - baseline) / baseline) * 100.0


def format_vs_baseline(current: float, baseline: float) -> str:
    """Human-readable delta vs baseline for terminal/HTML."""
    pct = pct_vs_baseline(current, baseline)
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.2f}% vs baseline ({current:.1%} / {baseline:.1%})"
