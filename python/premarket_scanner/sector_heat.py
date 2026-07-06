#!/usr/bin/env python3
"""Compute premarket sector heat from ~14 sector ETFs (including Biotech/XBI)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from universe import FALLBACK_SECTORS, SECTOR_ETFS

LOG_DIR = Path(__file__).resolve().parent / "logs"
OUTPUT_PATH = LOG_DIR / "sector_heat.json"


def _fetch_change_pct(symbol: str) -> float | None:
    try:
        import yfinance as yf
    except ImportError:
        return None

    try:
        ticker = yf.Ticker(symbol)
        info = ticker.fast_info
        last = float(getattr(info, "last_price", 0) or 0)
        prev = float(getattr(info, "previous_close", 0) or 0)
        if last and prev:
            return round((last - prev) / prev * 100, 4)
    except Exception:
        return None
    return None


def _sector_change(sector: str, etfs: list[str]) -> tuple[str, float | None]:
    for etf in etfs:
        change = _fetch_change_pct(etf)
        if change is not None:
            return etf, change

    for symbol in FALLBACK_SECTORS.get(sector, []):
        change = _fetch_change_pct(symbol)
        if change is not None:
            return symbol, change

    return etfs[0] if etfs else sector, None


def build_sector_heat() -> dict:
    rows = []
    for sector, etfs in SECTOR_ETFS.items():
        symbol, change_pct = _sector_change(sector, etfs)
        rows.append(
            {
                "sector": sector,
                "symbol": symbol,
                "etf": etfs[0] if etfs else None,
                "change_pct": change_pct,
                "fallback_used": symbol not in etfs,
            }
        )

    rows.sort(key=lambda row: (row["change_pct"] is None, -(row["change_pct"] or 0)))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sector_count": len(rows),
        "sectors": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Premarket sector heat scanner")
    parser.add_argument("--once", action="store_true", help="Run one scan and exit")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="JSON output path")
    args = parser.parse_args(argv)

    payload = build_sector_heat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(payload['sectors'])} sectors to {args.output}")
    if not args.once:
        print("Use --once for single-run mode.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
