"""SQLite persistence for trades, positions, signals, and bot state."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class StoredPosition:
    pos_key: str
    ticker: str
    side: str
    count: int
    entry_price: float
    current_price: float
    unrealized_pnl: float
    opened_at: float
    peak_price: float = 0.0
    trough_price: float = 0.0
    pattern_type: str = ""
    sport: str = ""
    entry_signal_id: str = ""
    # Realized PnL accumulated from scale-outs while this position is still open.
    # Added to the final exit's PnL when reporting the trade outcome to learning,
    # so a position that scales out at +$0.23 then trails out at +$0.28 is
    # attributed +$0.51 to its pattern (not just +$0.28).
    realized_partial_pnl: float = 0.0


@dataclass
class StoredTrade:
    trade_id: str
    ticker: str
    side: str
    action: str
    count: int
    price: float
    pnl: float
    timestamp: float
    mode: str
    signal_type: str
    reason: str


@dataclass
class StoredSignalOutcome:
    outcome_id: str
    signal_id: str
    ticker: str
    sport: str
    pattern_type: str
    entry_price: float
    exit_price: float
    pnl: float
    outcome: str
    entry_timestamp: float
    exit_timestamp: float
    exit_reason: str


@dataclass
class StoredSignal:
    signal_id: str
    ticker: str
    signal_type: str
    side: str
    price: float
    reason: str
    pattern_type: str
    timestamp: float
    mode: str


class TradingStore:
    """Shared SQLite store for the bot and dashboard."""

    def __init__(self, sqlite_path: str, initial_bankroll: float = 1000.0):
        path = Path(sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.initial_bankroll = initial_bankroll
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS bot_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS positions (
                pos_key TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                count INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL NOT NULL DEFAULT 0,
                unrealized_pnl REAL NOT NULL DEFAULT 0,
                opened_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                action TEXT NOT NULL,
                count INTEGER NOT NULL,
                price REAL NOT NULL,
                pnl REAL NOT NULL DEFAULT 0,
                timestamp REAL NOT NULL,
                mode TEXT NOT NULL,
                signal_type TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS signals (
                signal_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                pattern_type TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                mode TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades(timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(timestamp DESC);

            CREATE TABLE IF NOT EXISTS signal_outcomes (
                outcome_id TEXT PRIMARY KEY,
                signal_id TEXT NOT NULL,
                ticker TEXT NOT NULL,
                sport TEXT NOT NULL DEFAULT '',
                pattern_type TEXT NOT NULL DEFAULT '',
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                pnl REAL NOT NULL,
                outcome TEXT NOT NULL,
                entry_timestamp REAL NOT NULL,
                exit_timestamp REAL NOT NULL,
                exit_reason TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_outcomes_pattern ON signal_outcomes(pattern_type);
            CREATE INDEX IF NOT EXISTS idx_outcomes_sport ON signal_outcomes(sport);

            CREATE TABLE IF NOT EXISTS market_titles (
                ticker TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                event_ticker TEXT NOT NULL DEFAULT '',
                sport TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );
            """
        )
        if self.get_state("initial_bankroll") is None:
            self.set_state("initial_bankroll", str(self.initial_bankroll))
        if self.get_state("realized_pnl") is None:
            self.set_state("realized_pnl", "0")
        if self.get_state("bot_running") is None:
            self.set_state("bot_running", "false")
        self._migrate_positions_peak_columns()
        self._conn.commit()

    def _migrate_positions_peak_columns(self) -> None:
        """Add peak_price / trough_price / pattern / sport columns to old DBs.

        ``CREATE TABLE IF NOT EXISTS`` doesn't add columns to a pre-existing
        table, so a fresh DB has them but an upgraded one needs ALTER.

        - peak/trough: lost trailing-stop high-water mark on restart
        - pattern_type/sport: lost learning attribution on restart (closed
          positions were tagged with empty pattern, silently corrupting the
          learning gate's win-rate stats).
        """
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(positions)")}
        if "peak_price" not in cols:
            self._conn.execute(
                "ALTER TABLE positions ADD COLUMN peak_price REAL NOT NULL DEFAULT 0"
            )
        if "trough_price" not in cols:
            self._conn.execute(
                "ALTER TABLE positions ADD COLUMN trough_price REAL NOT NULL DEFAULT 0"
            )
        if "pattern_type" not in cols:
            self._conn.execute(
                "ALTER TABLE positions ADD COLUMN pattern_type TEXT NOT NULL DEFAULT ''"
            )
        if "sport" not in cols:
            self._conn.execute(
                "ALTER TABLE positions ADD COLUMN sport TEXT NOT NULL DEFAULT ''"
            )
        if "entry_signal_id" not in cols:
            self._conn.execute(
                "ALTER TABLE positions ADD COLUMN entry_signal_id TEXT NOT NULL DEFAULT ''"
            )
        if "realized_partial_pnl" not in cols:
            self._conn.execute(
                "ALTER TABLE positions ADD COLUMN realized_partial_pnl REAL NOT NULL DEFAULT 0"
            )

    def close(self) -> None:
        self._conn.close()

    def set_state(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO bot_state (key, value) VALUES (?, ?)",
            (key, value),
        )
        self._conn.commit()

    def get_state(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._conn.execute(
            "SELECT value FROM bot_state WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def upsert_market_title(
        self, ticker: str, title: str, event_ticker: str = "", sport: str = ""
    ) -> None:
        """Cache the human-readable market title for dashboard display.

        Tickers like KXATPMATCH-26MAY24BUSRUB-RUB are unreadable; the cached
        title (\"Will Andrey Rublev win the Buse vs Rublev: Round Of 128 match?\")
        is shown next to or instead of the ticker.
        """
        if not ticker or not title:
            return
        self._conn.execute(
            """
            INSERT INTO market_titles (ticker, title, event_ticker, sport, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                title = excluded.title,
                event_ticker = excluded.event_ticker,
                sport = excluded.sport,
                updated_at = excluded.updated_at
            """,
            (ticker, title, event_ticker, sport, time.time()),
        )
        self._conn.commit()

    def get_market_title(self, ticker: str) -> str:
        row = self._conn.execute(
            "SELECT title FROM market_titles WHERE ticker = ?", (ticker,)
        ).fetchone()
        return row["title"] if row else ""

    def get_event_ticker(self, market_ticker: str) -> str:
        """Event (match/game) key for a market ticker — shared by both sides."""
        from src.markets.scanner import resolve_event_ticker

        row = self._conn.execute(
            "SELECT event_ticker FROM market_titles WHERE ticker = ?",
            (market_ticker,),
        ).fetchone()
        stored = row["event_ticker"] if row else ""
        return resolve_event_ticker(market_ticker, stored or "")

    def count_buy_trades_for_event(self, event_ticker: str, mode: str) -> int:
        """Count buy (entry) fills for any market in the same event."""
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS n FROM trades
            WHERE action = 'buy' AND mode = ?
              AND (ticker = ? OR ticker LIKE ?)
            """,
            (mode, event_ticker, f"{event_ticker}-%"),
        ).fetchone()
        return int(row["n"] or 0)

    def event_buy_counts(self, mode: str) -> dict[str, int]:
        """Buy counts keyed by event_ticker (for restoring per-game caps)."""
        from src.markets.scanner import resolve_event_ticker

        rows = self._conn.execute(
            "SELECT ticker FROM trades WHERE action = 'buy' AND mode = ?",
            (mode,),
        ).fetchall()
        counts: dict[str, int] = {}
        for r in rows:
            event = resolve_event_ticker(r["ticker"])
            counts[event] = counts.get(event, 0) + 1
        return counts

    def get_market_titles(self, tickers: list[str]) -> dict[str, str]:
        if not tickers:
            return {}
        placeholders = ",".join("?" for _ in tickers)
        rows = self._conn.execute(
            f"SELECT ticker, title FROM market_titles WHERE ticker IN ({placeholders})",
            tickers,
        ).fetchall()
        return {r["ticker"]: r["title"] for r in rows}

    def set_live_balance(self, balance_dollars: float) -> None:
        """Persist fetched Kalshi account balance without touching bot mode/PnL."""
        self.set_state("live_balance", str(balance_dollars))
        self.set_state("updated_at", str(time.time()))

    def sync_bot_status(
        self,
        *,
        mode: str,
        realized_pnl: float,
        markets_tracked: int = 0,
        live_balance: Optional[float] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        self.set_state("mode", mode)
        self.set_state("realized_pnl", str(realized_pnl))
        self.set_state("markets_tracked", str(markets_tracked))
        self.set_state("updated_at", str(time.time()))
        if live_balance is not None:
            self.set_state("live_balance", str(live_balance))
        if extra:
            self.set_state("extra", json.dumps(extra))

    def upsert_position(
        self,
        pos_key: str,
        ticker: str,
        side: str,
        count: int,
        entry_price: float,
        current_price: float,
        unrealized_pnl: float,
        opened_at: float,
        peak_price: float = 0.0,
        trough_price: float = 0.0,
        pattern_type: str = "",
        sport: str = "",
        entry_signal_id: str = "",
        realized_partial_pnl: float = 0.0,
    ) -> None:
        # Preserve existing fields if caller passes empty/zero defaults — that's
        # how we avoid losing peak/trough/pattern data when the broker syncs
        # without knowing the original entry context.
        existing = self._conn.execute(
            "SELECT peak_price, trough_price, pattern_type, sport, entry_signal_id, "
            "realized_partial_pnl "
            "FROM positions WHERE pos_key = ?",
            (pos_key,),
        ).fetchone()
        if existing is not None:
            if peak_price == 0.0:
                peak_price = existing["peak_price"] or 0.0
            if trough_price == 0.0:
                trough_price = existing["trough_price"] or 0.0
            if not pattern_type:
                pattern_type = existing["pattern_type"] or ""
            if not sport:
                sport = existing["sport"] or ""
            if not entry_signal_id:
                entry_signal_id = existing["entry_signal_id"] or ""
            # realized_partial_pnl: only overwrite if caller explicitly passed
            # a non-zero value. Otherwise preserve accumulated scale-out PnL.
            if realized_partial_pnl == 0.0:
                realized_partial_pnl = (
                    existing["realized_partial_pnl"]
                    if "realized_partial_pnl" in existing.keys() else 0.0
                ) or 0.0
        self._conn.execute(
            """
            INSERT OR REPLACE INTO positions
            (pos_key, ticker, side, count, entry_price, current_price,
             unrealized_pnl, opened_at, peak_price, trough_price,
             pattern_type, sport, entry_signal_id, realized_partial_pnl)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (pos_key, ticker, side, count, entry_price, current_price,
             unrealized_pnl, opened_at, peak_price, trough_price,
             pattern_type, sport, entry_signal_id, realized_partial_pnl),
        )
        self._conn.commit()

    def remove_position(self, pos_key: str) -> None:
        self._conn.execute("DELETE FROM positions WHERE pos_key = ?", (pos_key,))
        self._conn.commit()

    def clear_positions(self) -> None:
        self._conn.execute("DELETE FROM positions")
        self._conn.commit()

    def reset_trading_data(self, initial_bankroll: Optional[float] = None) -> dict:
        """Wipe all trade history, signals, positions, and learning outcomes.

        Preserves: market_titles cache, bot_state config (mode etc.), and the
        DB schema itself. Resets realized_pnl to 0 and (optionally) the
        initial_bankroll to a new starting amount.

        Returns a summary dict with row counts that were deleted.
        """
        counts = {}
        for table in ("positions", "trades", "signals", "signal_outcomes"):
            cur = self._conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
            counts[table] = cur["c"] if cur else 0
            self._conn.execute(f"DELETE FROM {table}")
        # Reset bankroll-related state but preserve config keys (mode, etc.)
        self.set_state("realized_pnl", "0")
        if initial_bankroll is not None:
            self.set_state("initial_bankroll", str(float(initial_bankroll)))
            self.initial_bankroll = float(initial_bankroll)
        # Clear any persisted live_balance so dashboard doesn't show stale data
        self.set_state("live_balance", "")
        self._conn.commit()
        counts["initial_bankroll"] = float(
            self.get_state("initial_bankroll", "1000") or 1000
        )
        return counts

    def list_positions(self) -> list[StoredPosition]:
        rows = self._conn.execute(
            "SELECT * FROM positions ORDER BY opened_at DESC"
        ).fetchall()
        return [
            StoredPosition(
                pos_key=r["pos_key"],
                ticker=r["ticker"],
                side=r["side"],
                count=r["count"],
                entry_price=r["entry_price"],
                current_price=r["current_price"],
                unrealized_pnl=r["unrealized_pnl"],
                opened_at=r["opened_at"],
                peak_price=r["peak_price"] if "peak_price" in r.keys() else 0.0,
                trough_price=r["trough_price"] if "trough_price" in r.keys() else 0.0,
                pattern_type=r["pattern_type"] if "pattern_type" in r.keys() else "",
                sport=r["sport"] if "sport" in r.keys() else "",
                entry_signal_id=r["entry_signal_id"] if "entry_signal_id" in r.keys() else "",
                realized_partial_pnl=(
                    r["realized_partial_pnl"]
                    if "realized_partial_pnl" in r.keys() else 0.0
                ),
            )
            for r in rows
        ]

    def add_trade(
        self,
        trade_id: str,
        ticker: str,
        side: str,
        action: str,
        count: int,
        price: float,
        pnl: float,
        timestamp: float,
        mode: str,
        signal_type: str = "",
        reason: str = "",
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO trades
            (trade_id, ticker, side, action, count, price, pnl, timestamp, mode, signal_type, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (trade_id, ticker, side, action, count, price, pnl, timestamp, mode, signal_type, reason),
        )
        self._conn.commit()

    def list_trades(
        self,
        limit: int = 50,
        *,
        ticker: Optional[str] = None,
        mode: Optional[str] = None,
        action: Optional[str] = None,
    ) -> list[StoredTrade]:
        query = "SELECT * FROM trades WHERE 1=1"
        params: list[Any] = []
        if ticker:
            query += " AND ticker LIKE ?"
            params.append(f"%{ticker}%")
        if mode:
            query += " AND mode = ?"
            params.append(mode)
        if action:
            query += " AND action = ?"
            params.append(action)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [
            StoredTrade(
                trade_id=r["trade_id"],
                ticker=r["ticker"],
                side=r["side"],
                action=r["action"],
                count=r["count"],
                price=r["price"],
                pnl=r["pnl"],
                timestamp=r["timestamp"],
                mode=r["mode"],
                signal_type=r["signal_type"],
                reason=r["reason"],
            )
            for r in rows
        ]

    def today_realized_pnl(self, *, mode: Optional[str] = None) -> float:
        """Sum sell-side P&L for trades closed today (local calendar day)."""
        import time

        today = time.strftime("%Y-%m-%d")
        trades = self.list_trades(limit=10000, mode=mode, action="sell")
        total = 0.0
        for t in trades:
            if t.timestamp and time.strftime("%Y-%m-%d", time.localtime(t.timestamp)) == today:
                total += float(t.pnl or 0)
        return total

    def add_signal(
        self,
        signal_id: str,
        ticker: str,
        signal_type: str,
        side: str,
        price: float,
        reason: str,
        pattern_type: str,
        timestamp: float,
        mode: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO signals
            (signal_id, ticker, signal_type, side, price, reason, pattern_type, timestamp, mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (signal_id, ticker, signal_type, side, price, reason, pattern_type, timestamp, mode),
        )
        self._conn.commit()

    def list_signals(
        self,
        limit: int = 50,
        *,
        ticker: Optional[str] = None,
        pattern_type: Optional[str] = None,
        signal_type: Optional[str] = None,
    ) -> list[StoredSignal]:
        query = "SELECT * FROM signals WHERE 1=1"
        params: list[Any] = []
        if ticker:
            query += " AND ticker LIKE ?"
            params.append(f"%{ticker}%")
        if pattern_type:
            query += " AND pattern_type LIKE ?"
            params.append(f"%{pattern_type}%")
        if signal_type:
            query += " AND signal_type LIKE ?"
            params.append(f"%{signal_type}%")
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [
            StoredSignal(
                signal_id=r["signal_id"],
                ticker=r["ticker"],
                signal_type=r["signal_type"],
                side=r["side"],
                price=r["price"],
                reason=r["reason"],
                pattern_type=r["pattern_type"],
                timestamp=r["timestamp"],
                mode=r["mode"],
            )
            for r in rows
        ]

    def set_bot_runtime(
        self,
        *,
        running: Optional[bool] = None,
        started_at: Optional[float] = None,
        last_scan_at: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        if running is not None:
            self.set_state("bot_running", "true" if running else "false")
        if started_at is not None:
            self.set_state("bot_started_at", str(started_at))
        if last_scan_at is not None:
            self.set_state("bot_last_scan_at", str(last_scan_at))
        if error is not None:
            if error:
                self.set_state("bot_last_error", error)
            else:
                self._conn.execute("DELETE FROM bot_state WHERE key = 'bot_last_error'")
                self._conn.commit()

    def get_bot_runtime(self) -> dict[str, Any]:
        running = (self.get_state("bot_running", "false") or "false") == "true"
        started_raw = self.get_state("bot_started_at")
        scan_raw = self.get_state("bot_last_scan_at")
        return {
            "running": running,
            "started_at": float(started_raw) if started_raw else None,
            "last_scan_at": float(scan_raw) if scan_raw else None,
            "last_error": self.get_state("bot_last_error"),
        }

    def snapshot(self) -> dict[str, Any]:
        initial = float(self.get_state("initial_bankroll", "1000") or 1000)
        realized = float(self.get_state("realized_pnl", "0") or 0)
        positions = self.list_positions()
        unrealized = sum(p.unrealized_pnl for p in positions)
        exposure = sum(p.entry_price * p.count for p in positions)
        mode = self.get_state("mode", "unknown") or "unknown"
        live_balance_raw = self.get_state("live_balance")
        live_balance = float(live_balance_raw) if live_balance_raw else None
        balance_fetched_raw = self.get_state("kalshi_balance_fetched_at")
        balance_fetched_at = float(balance_fetched_raw) if balance_fetched_raw else None
        extra_raw = self.get_state("extra")
        extra: dict[str, Any] = {}
        if extra_raw:
            try:
                extra = json.loads(extra_raw)
            except Exception:
                extra = {}

        # Paper / alerts modes track a virtual bankroll that reflects bot PnL.
        # Only live mode should show the real Kalshi account balance — using
        # the Kalshi balance in paper mode confuses users into thinking their
        # paper trades aren't moving anything.
        if mode == "live" and live_balance is not None:
            bankroll = live_balance
        else:
            bankroll = initial + realized + unrealized

        updated_at = self.get_state("updated_at")
        bot_runtime = self.get_bot_runtime()
        return {
            "mode": mode,
            **bot_runtime,
            "initial_bankroll": round(initial, 2),
            "kalshi_balance": round(live_balance, 2) if live_balance is not None else None,
            "bankroll": round(bankroll, 2),
            "balance_updated_at": balance_fetched_at,
            "balance_error": self.get_state("kalshi_balance_error") or None,
            "exposure": round(exposure, 2),
            "realized_pnl": round(realized, 2),
            "unrealized_pnl": round(unrealized, 2),
            "total_pnl": round(realized + unrealized, 2),
            "open_positions": len(positions),
            "markets_tracked": int(self.get_state("markets_tracked", "0") or 0),
            "live_safety_halted": bool(extra.get("safety_halted"))
            or (self.get_state("live_safety_halted", "false") == "true"),
            "live_safety_reason": extra.get("safety_reason")
            or self.get_state("live_safety_reason", ""),
            "live_safety_resume_at": extra.get("safety_resume_at"),
            "live_api_failures": int(
                extra.get("api_failures", self.get_state("live_api_failures", "0") or 0)
            ),
            "live_order_failures": int(
                extra.get("order_failures", self.get_state("live_order_failures", "0") or 0)
            ),
            "live_last_decision": self.get_state("live_last_decision", "") or "",
            "updated_at": float(updated_at) if updated_at else None,
            "positions": [
                {
                    "ticker": p.ticker,
                    "title": self.get_market_title(p.ticker),
                    "side": p.side,
                    "count": p.count,
                    "entry_price": round(p.entry_price, 4),
                    "current_price": round(p.current_price, 4),
                    "unrealized_pnl": round(p.unrealized_pnl, 4),
                    "opened_at": p.opened_at,
                    "peak_price": round(p.peak_price, 4) if p.peak_price else 0,
                    "trough_price": round(p.trough_price, 4) if p.trough_price else 0,
                    "pattern_type": p.pattern_type,
                    "sport": p.sport,
                }
                for p in positions
            ],
            "trades": [
                {
                    "trade_id": t.trade_id,
                    "ticker": t.ticker,
                    "title": self.get_market_title(t.ticker),
                    "side": t.side,
                    "action": t.action,
                    "count": t.count,
                    "price": round(t.price, 4),
                    "pnl": round(t.pnl, 4),
                    "timestamp": t.timestamp,
                    "mode": t.mode,
                    "signal_type": t.signal_type,
                    "reason": t.reason,
                }
                for t in self.list_trades(limit=30)
            ],
            "signals": [
                {
                    "signal_id": s.signal_id,
                    "ticker": s.ticker,
                    "title": self.get_market_title(s.ticker),
                    "signal_type": s.signal_type,
                    "side": s.side,
                    "price": round(s.price, 4),
                    "reason": s.reason,
                    "pattern_type": s.pattern_type,
                    "timestamp": s.timestamp,
                    "mode": s.mode,
                }
                for s in self.list_signals(limit=30)
            ],
            "pattern_stats": self.get_pattern_stats(),
        }

    def record_signal_outcome(
        self,
        outcome_id: str,
        signal_id: str,
        ticker: str,
        sport: str,
        pattern_type: str,
        entry_price: float,
        exit_price: float,
        pnl: float,
        entry_timestamp: float,
        exit_timestamp: float,
        exit_reason: str = "",
    ) -> None:
        if pnl > 0:
            outcome = "win"
        elif pnl < 0:
            outcome = "loss"
        else:
            outcome = "breakeven"
        self._conn.execute(
            """
            INSERT OR REPLACE INTO signal_outcomes
            (outcome_id, signal_id, ticker, sport, pattern_type, entry_price, exit_price,
             pnl, outcome, entry_timestamp, exit_timestamp, exit_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                outcome_id,
                signal_id,
                ticker,
                sport,
                pattern_type,
                entry_price,
                exit_price,
                pnl,
                outcome,
                entry_timestamp,
                exit_timestamp,
                exit_reason,
            ),
        )
        self._conn.commit()

    def list_signal_outcomes(
        self,
        limit: int = 100,
        *,
        pattern_type: Optional[str] = None,
        sport: Optional[str] = None,
    ) -> list[StoredSignalOutcome]:
        query = "SELECT * FROM signal_outcomes WHERE 1=1"
        params: list[Any] = []
        if pattern_type:
            query += " AND pattern_type LIKE ?"
            params.append(f"%{pattern_type}%")
        if sport:
            query += " AND sport = ?"
            params.append(sport)
        query += " ORDER BY exit_timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [
            StoredSignalOutcome(
                outcome_id=r["outcome_id"],
                signal_id=r["signal_id"],
                ticker=r["ticker"],
                sport=r["sport"],
                pattern_type=r["pattern_type"],
                entry_price=r["entry_price"],
                exit_price=r["exit_price"],
                pnl=r["pnl"],
                outcome=r["outcome"],
                entry_timestamp=r["entry_timestamp"],
                exit_timestamp=r["exit_timestamp"],
                exit_reason=r["exit_reason"],
            )
            for r in rows
        ]

    def get_pattern_stats(self, min_samples: int = 1) -> list[dict[str, Any]]:
        """Win rate and P&L aggregated by pattern_type and sport."""
        rows = self._conn.execute(
            """
            SELECT
                pattern_type,
                sport,
                COUNT(*) AS trades,
                SUM(CASE WHEN outcome = 'win' THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN outcome = 'loss' THEN 1 ELSE 0 END) AS losses,
                SUM(pnl) AS total_pnl,
                AVG(pnl) AS avg_pnl
            FROM signal_outcomes
            WHERE pattern_type != ''
            GROUP BY pattern_type, sport
            ORDER BY trades DESC
            """
        ).fetchall()
        stats: list[dict[str, Any]] = []
        for r in rows:
            trades = int(r["trades"])
            if trades < min_samples:
                continue
            wins = int(r["wins"] or 0)
            win_rate = wins / trades if trades else 0.0
            stats.append({
                "pattern_type": r["pattern_type"],
                "sport": r["sport"],
                "trades": trades,
                "wins": wins,
                "losses": int(r["losses"] or 0),
                "win_rate": round(win_rate, 4),
                "total_pnl": round(float(r["total_pnl"] or 0), 4),
                "avg_pnl": round(float(r["avg_pnl"] or 0), 4),
            })
        return stats

    def get_pattern_confidence_multiplier(
        self,
        pattern_type: str,
        sport: str = "",
        min_samples: int = 5,
    ) -> float:
        """
        Optional weight adjustment from historical win rate (0.85–1.15).
        Returns 1.0 when insufficient data.
        """
        query = """
            SELECT COUNT(*) AS trades,
                   SUM(CASE WHEN outcome = 'win' THEN 1 ELSE 0 END) AS wins
            FROM signal_outcomes
            WHERE pattern_type = ?
        """
        params: list[Any] = [pattern_type]
        if sport:
            query += " AND sport = ?"
            params.append(sport)
        row = self._conn.execute(query, params).fetchone()
        if not row or int(row["trades"]) < min_samples:
            return 1.0
        win_rate = int(row["wins"]) / int(row["trades"])
        # Map 0.3–0.7 win rate to 0.85–1.15 multiplier
        return round(0.85 + (win_rate - 0.3) * 0.75, 3)
