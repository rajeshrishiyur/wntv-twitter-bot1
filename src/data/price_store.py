"""In-memory and SQLite price history storage."""

from __future__ import annotations

import sqlite3
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional


@dataclass
class PriceTick:
    price: float
    timestamp: float


class PriceStore:
    """Per-market rolling price history with optional SQLite persistence."""

    def __init__(
        self,
        sqlite_path: Optional[str] = None,
        max_ticks_in_memory: int = 500,
    ):
        self.max_ticks = max_ticks_in_memory
        self._memory: dict[str, Deque[PriceTick]] = defaultdict(
            lambda: deque(maxlen=max_ticks_in_memory)
        )
        self._conn: Optional[sqlite3.Connection] = None
        if sqlite_path:
            path = Path(sqlite_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path))
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS price_ticks (
                    ticker TEXT NOT NULL,
                    price REAL NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ticks_ticker_ts ON price_ticks(ticker, ts)"
            )
            self._conn.commit()
            self._warm_load_recent_ticks()

    def _warm_load_recent_ticks(self) -> None:
        """Hydrate the in-memory rolling buffers from SQLite on startup.

        Without this, a dashboard restart wipes the rolling history that
        strategy patterns and trailing exits depend on. The strategy would
        return early ("not enough price ticks") for ~80s, leaving any
        restored open position unmanaged during that window.
        """
        if not self._conn:
            return
        try:
            cur = self._conn.execute(
                "SELECT DISTINCT ticker FROM price_ticks"
            )
            tickers = [r[0] for r in cur.fetchall()]
            for ticker in tickers:
                cur = self._conn.execute(
                    "SELECT price, ts FROM price_ticks WHERE ticker = ? "
                    "ORDER BY ts DESC LIMIT ?",
                    (ticker, self.max_ticks),
                )
                rows = list(reversed(cur.fetchall()))
                for price, ts in rows:
                    self._memory[ticker].append(PriceTick(price=price, timestamp=ts))
        except Exception:
            # Best-effort warm-load; do not block startup on history issues.
            pass

    def add(self, ticker: str, price: float, timestamp: Optional[float] = None) -> None:
        ts = timestamp if timestamp is not None else time.time()
        tick = PriceTick(price=price, timestamp=ts)
        self._memory[ticker].append(tick)
        if self._conn:
            self._conn.execute(
                "INSERT INTO price_ticks (ticker, price, ts) VALUES (?, ?, ?)",
                (ticker, price, ts),
            )
            self._conn.commit()

    def get_prices(self, ticker: str) -> list[float]:
        return [t.price for t in self._memory[ticker]]

    def get_timestamps(self, ticker: str) -> list[float]:
        return [t.timestamp for t in self._memory[ticker]]

    def get_ticks(self, ticker: str) -> list[PriceTick]:
        return list(self._memory[ticker])

    def latest(self, ticker: str) -> Optional[PriceTick]:
        ticks = self._memory[ticker]
        return ticks[-1] if ticks else None

    def count(self, ticker: str) -> int:
        return len(self._memory[ticker])

    def rolling_std(self, ticker: str, window: int) -> float:
        prices = self.get_prices(ticker)
        if len(prices) < 2:
            return 0.0
        sample = prices[-window:] if len(prices) >= window else prices
        mean = sum(sample) / len(sample)
        variance = sum((p - mean) ** 2 for p in sample) / len(sample)
        return variance**0.5

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
