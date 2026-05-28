#!/usr/bin/env python3
"""Kalshi Sports Trading Bot — CLI entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

import uvicorn
import yaml
from dotenv import load_dotenv

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.dashboard.app import create_app
from src.kalshi.client import KalshiClient
from src.markets.scanner import MarketScanner
from src.trading.engine import TradingEngine
from src.utils.logging import setup_logging


def load_config(path: str | Path = "config.yaml") -> dict:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open() as f:
        return yaml.safe_load(f)


def resolve_mode(config: dict, cli_mode: str | None) -> str:
    return (
        cli_mode
        or os.getenv("TRADING_MODE")
        or config.get("trading", {}).get("mode", "paper")
    ).lower()


def build_client(config: dict) -> KalshiClient:
    from src.kalshi import credentials as creds_mod

    env, api_key, key_path = creds_mod.resolve_credentials()
    if not env:
        env = os.getenv("KALSHI_ENV") or config.get("kalshi", {}).get("env", "demo")

    if not api_key or not key_path:
        raise SystemExit(
            f"Missing Kalshi credentials for env '{env}'. "
            "Configure in dashboard Settings or set KALSHI_API_KEY / KALSHI_PRIVATE_KEY_PATH."
        )

    return KalshiClient(api_key_id=api_key, private_key_path=key_path, env=env)


def cmd_run(args: argparse.Namespace) -> None:
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logging(log_level)

    mode = resolve_mode(config, args.mode)
    if mode not in ("alerts", "paper", "live_dry", "live"):
        raise SystemExit(f"Invalid mode '{mode}'. Use alerts, paper, live_dry, or live.")

    if mode == "live":
        live_ok = os.getenv("LIVE_ENABLED", "false").lower() == "true"
        if not live_ok:
            raise SystemExit(
                "Live mode requires LIVE_ENABLED=true in .env for safety. "
                "Use paper mode for simulation."
            )

    client = build_client(config)
    engine = TradingEngine(client=client, config=config, mode=mode)

    print(f"Running in {mode.upper()} mode (env={os.getenv('KALSHI_ENV', 'demo')})")
    print("Press Ctrl+C to stop.\n")

    try:
        asyncio.run(engine.run_loop())
    except KeyboardInterrupt:
        engine.stop()
        print("\nStopped.")


def cmd_status(args: argparse.Namespace) -> None:
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    mode = resolve_mode(config, args.mode)
    client = build_client(config)
    engine = TradingEngine(client=client, config=config, mode=mode)
    engine.scan_markets()
    status = engine.status()
    print(json.dumps(status, indent=2))


def cmd_markets(args: argparse.Namespace) -> None:
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    client = build_client(config)
    market_cfg = config.get("markets", {})
    scanner = MarketScanner(
        client=client,
        allowed_sports=market_cfg.get("sports", ["nba", "ncaab", "wnba", "atp", "wta"]),
        min_volume_dollars=market_cfg.get("min_volume_dollars", 2_000_000),
        status=market_cfg.get("status", "open"),
    )
    markets = scanner.scan(limit=market_cfg.get("scan_limit", 200))

    if not markets:
        print("No qualifying markets found above volume threshold.")
        return

    print(f"{'TICKER':<30} {'SPORT':<8} {'VOLUME ($)':>14} {'LAST':>8}  TITLE")
    print("-" * 90)
    for m in markets:
        print(
            f"{m.ticker:<30} {m.sport:<8} {m.volume_dollars:>14,.0f} "
            f"{m.last_price:>8.4f}  {m.title[:40]}"
        )
    print(f"\nTotal: {len(markets)} markets")


def cmd_discover(args: argparse.Namespace) -> None:
    """Search Kalshi for markets/series by keywords (find unknown series tickers)."""
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    client = build_client(config)
    keywords = [k.lower() for k in args.keywords]
    require_all = args.match == "all"
    parlay_prefixes = (
        "KXMVE", "KXMULTI", "KXPARLAY", "KXCOMBO", "KXCROSSCATEGORY",
        "KXMULTIGAME", "KXMULTILEG",
    )

    def is_parlay(series: str, ticker: str) -> bool:
        s = (series or "").upper()
        t = (ticker or "").upper()
        return any(s.startswith(p) or t.startswith(p) for p in parlay_prefixes)

    # --series ATPMATCH (or list of series) restricts the query server-side,
    # avoiding the parlay flood that buries real sports markets.
    series_filters: list[str] = []
    if args.series:
        for s in args.series:
            s = s.strip().upper()
            if s and not s.startswith("KX"):
                s = "KX" + s
            series_filters.append(s)

    def matches_blob(blob: str) -> bool:
        if not keywords:
            return True
        if require_all:
            return all(kw in blob for kw in keywords)
        return any(kw in blob for kw in keywords)

    if args.series_only:
        try:
            resp = client.get_series_list(include_volume=True)
        except Exception as exc:
            print(f"Failed to fetch series list: {exc}")
            return
        series_list = resp.get("series", resp) if isinstance(resp, dict) else resp
        if not isinstance(series_list, list):
            series_list = []
        rows = []
        for s in series_list:
            blob = " ".join(
                str(s.get(k, "") or "")
                for k in ("ticker", "title", "category", "subtitle", "description")
            ).lower()
            if matches_blob(blob):
                rows.append(s)
        if not rows:
            print(f"No series matched: {' '.join(keywords) or '(all)'}")
            return
        print(f"\nFound {len(rows)} matching series:\n")
        print(f"{'SERIES':<24} {'CATEGORY':<14} TITLE")
        print("-" * 90)
        for s in rows[: args.limit]:
            print(
                f"{(s.get('ticker') or '').upper():<24} "
                f"{(s.get('category') or '—'):<14} "
                f"{(s.get('title') or '')[:50]}"
            )
        return

    seen_series: dict[str, int] = {}
    total_scanned = 0
    matches: list[dict] = []

    # Build the list of (series_ticker | None) queries to run.
    queries: list[Optional[str]] = series_filters if series_filters else [None]

    for query_series in queries:
        cursor: Optional[str] = None
        while True:
            resp = client.get_markets(
                status="open",
                limit=200,
                cursor=cursor,
                series_ticker=query_series,
            )
            ms = resp.get("markets", [])
            if not ms:
                break
            for m in ms:
                total_scanned += 1
                series = (m.get("series_ticker") or "").upper()
                ticker = m.get("ticker") or ""
                if not args.include_parlays and is_parlay(series, ticker):
                    continue
                if series:
                    seen_series[series] = seen_series.get(series, 0) + 1
                blob = " ".join(
                    str(m.get(k, "") or "")
                    for k in (
                        "ticker", "title", "yes_sub_title", "no_sub_title",
                        "event_ticker", "series_ticker", "category",
                    )
                ).lower()
                if matches_blob(blob):
                    matches.append(m)
            cursor = resp.get("cursor")
            if not cursor or total_scanned >= args.max_scan:
                break
        if total_scanned >= args.max_scan:
            break

    print(f"\nScanned {total_scanned} open markets across {len(seen_series)} unique series.")

    if matches:
        print(
            f"Found {len(matches)} matches for "
            f"{('ALL of' if require_all else 'ANY of')} {keywords}:\n"
        )
        print(f"{'SERIES':<22} {'TICKER':<36} TITLE")
        print("-" * 110)
        for m in matches[: args.limit]:
            series_out = (m.get("series_ticker") or "").upper()
            ticker_out = m.get("ticker") or ""
            # When Kalshi doesn't echo series_ticker, infer from ticker prefix.
            if not series_out and "-" in ticker_out:
                series_out = ticker_out.split("-", 1)[0].upper()
            print(
                f"{series_out:<22} "
                f"{ticker_out:<36} "
                f"{(m.get('title') or '')[:50]}"
            )
        print()
    else:
        print(f"No markets matched: {' '.join(keywords)}\n")

    # Always show series — useful even when keyword match failed
    sports_like = [
        s for s in seen_series
        if any(
            tok in s
            for tok in (
                "ATP", "TENNIS", "FRENCH", "ROLAND", "WIMB", "USO", "AUSO",
                "SLAM", "NBA", "NFL", "MLB", "NHL", "IPL", "CRICKET",
                "GAME", "MATCH", "SPORT",
            )
        )
    ]
    if sports_like:
        print("Sports-like series tickers seen (filtered):")
        for s in sorted(sports_like, key=lambda x: -seen_series[x])[: args.limit]:
            print(f"  {s:<24} ({seen_series[s]} markets)")
        print(
            "\nTo add one to the bot, edit config.yaml under "
            "markets.bot_series and markets.series_tickers."
        )
    else:
        top = sorted(seen_series.items(), key=lambda x: -x[1])[:15]
        print("Top series seen (no obvious sports series — try --series-only):")
        for s, n in top:
            print(f"  {s:<24} ({n} markets)")


def cmd_inspect(args: argparse.Namespace) -> None:
    """Dump a single Kalshi market's raw fields and live-state classification."""
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    client = build_client(config)
    try:
        resp = client.get_market(args.ticker)
    except Exception as exc:
        raise SystemExit(f"Failed to fetch {args.ticker}: {exc}")
    market = resp.get("market", resp)
    from src.markets.scanner import classify_live_state

    state = classify_live_state(market)
    print(f"\n=== {args.ticker} ===")
    print(f"Live-state classification: {state}\n")
    print("Timing fields seen on this market:")
    for k in sorted(market.keys()):
        if any(t in k.lower() for t in ("time", "date", "expiration", "expir", "open", "close")):
            print(f"  {k} = {market[k]!r}")
    print("\nFull market JSON (truncated to 80 chars per field):")
    for k, v in sorted(market.items()):
        s = repr(v)
        if len(s) > 80:
            s = s[:77] + "..."
        print(f"  {k}: {s}")


def cmd_close(args: argparse.Namespace) -> None:
    """Manually close one or all open paper positions in the DB.

    Useful when a position is stuck from a prior bug or you want to flatten
    everything before changing strategy parameters. Records an EXIT trade
    using the position's last known current_price (or entry if missing).
    """
    import time as _t
    import uuid as _uu

    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    from src.data.trading_store import TradingStore

    db_path = config.get("data", {}).get("trading_db_path", "data/trading.db")
    if not Path(db_path).is_absolute():
        db_path = str(ROOT / db_path)
    store = TradingStore(db_path)

    positions = store.list_positions()
    if not positions:
        print("No open positions to close.")
        return

    target = args.ticker.upper() if args.ticker else None
    matches = [p for p in positions if not target or target in p.ticker.upper()]
    if not matches:
        print(f"No open positions match ticker filter: {args.ticker}")
        return

    print(f"Closing {len(matches)} position(s):")
    for p in matches:
        exit_price = p.current_price or p.entry_price
        pnl = (exit_price - p.entry_price) * p.count
        store.add_trade(
            trade_id=str(_uu.uuid4())[:8],
            ticker=p.ticker, side=p.side, action="sell",
            count=p.count, price=exit_price, pnl=pnl,
            timestamp=_t.time(), mode="paper",
            signal_type="EXIT", reason="manual close via CLI",
        )
        store.remove_position(p.pos_key)
        print(f"  {p.ticker} qty={p.count} entry={p.entry_price:.4f} "
              f"exit={exit_price:.4f}  P&L=${pnl:+.4f}")
    print(
        "\nNOTE: if the dashboard is currently running, also click "
        "Bot Control > Stop Bot then Start Bot so the in-memory broker "
        "re-reads positions from the cleaned DB."
    )


def cmd_reset(args: argparse.Namespace) -> None:
    """Wipe trade/position/signal/learning history and reset paper bankroll.

    Preserves the schema, market_titles cache, and bot config (mode, etc.).
    Designed for "start fresh" — typically used after fixing a bug where
    historical learning data is misattributed and you want a clean slate.

    The bot must be stopped before running this (or restart it after) so the
    in-memory broker re-reads from the cleaned DB.
    """
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    from src.data.trading_store import TradingStore

    db_path = config.get("data", {}).get("trading_db_path", "data/trading.db")
    if not Path(db_path).is_absolute():
        db_path = str(ROOT / db_path)
    store = TradingStore(db_path)

    new_bankroll = args.bankroll if args.bankroll else None

    # Show what's about to be wiped
    counts_before = {
        "positions": store._conn.execute("SELECT COUNT(*) c FROM positions").fetchone()["c"],
        "trades": store._conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"],
        "signals": store._conn.execute("SELECT COUNT(*) c FROM signals").fetchone()["c"],
        "signal_outcomes": store._conn.execute("SELECT COUNT(*) c FROM signal_outcomes").fetchone()["c"],
    }
    current_bankroll = float(store.get_state("initial_bankroll", "1000") or 1000)
    current_realized = float(store.get_state("realized_pnl", "0") or 0)

    print("=" * 60)
    print("RESET TRADING DATA")
    print("=" * 60)
    print(f"  positions to delete:        {counts_before['positions']}")
    print(f"  trades to delete:           {counts_before['trades']}")
    print(f"  signals to delete:          {counts_before['signals']}")
    print(f"  learning outcomes to wipe:  {counts_before['signal_outcomes']}")
    print(f"  current initial_bankroll:   ${current_bankroll:.2f}")
    print(f"  current realized_pnl:       ${current_realized:+.2f}")
    if new_bankroll:
        print(f"  NEW bankroll will be:       ${new_bankroll:.2f}")
    else:
        print(f"  bankroll will stay at:      ${current_bankroll:.2f} (use --bankroll to change)")
    print(f"\nPRESERVED: market_titles cache, bot mode, credentials, schema")
    print()

    if not args.yes:
        resp = input("Type 'reset' to confirm: ").strip().lower()
        if resp != "reset":
            print("Cancelled.")
            return

    result = store.reset_trading_data(initial_bankroll=new_bankroll)
    print()
    print("Reset complete:")
    for k in ("positions", "trades", "signals", "signal_outcomes"):
        print(f"  {k}: {result[k]} rows deleted")
    print(f"  initial_bankroll: ${result['initial_bankroll']:.2f}")
    print(f"  realized_pnl: $0.00")
    print()
    print(
        "NOTE: if the dashboard is currently running, click Bot Control > "
        "Stop Bot then Start Bot so the in-memory broker re-reads the "
        "cleaned DB. Otherwise the running bot will keep its in-memory state."
    )


def cmd_baseline_monitor(args: argparse.Namespace) -> None:
    from scripts.baseline_monitor import main as run_baseline_monitor

    argv: list[str] = []
    if args.ticker:
        argv.extend(["--ticker", args.ticker])
    if args.sport:
        argv.extend(["--sport", args.sport])
    if args.list_markets:
        argv.append("--list")
    if args.side:
        argv.extend(["--side", args.side])
    if args.interval is not None:
        argv.extend(["--interval", str(args.interval)])
    if args.output:
        argv.extend(["--output", args.output])
    if args.display:
        argv.extend(["--display", args.display])
    if args.no_2b_alerts:
        argv.append("--no-2b-alerts")
    if args.open_browser:
        argv.append("--open")
    if args.config:
        argv.extend(["--config", args.config])
    run_baseline_monitor(argv)


def cmd_dashboard(args: argparse.Namespace) -> None:
    load_dotenv(ROOT / ".env")
    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    host = args.host or os.getenv("DASHBOARD_HOST", "127.0.0.1")
    port = int(args.port or os.getenv("DASHBOARD_PORT", "8080"))
    config_path = str(Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config)
    app = create_app(config=config, config_path=config_path)

    print(f"Starting dashboard at http://{host}:{port}")
    print("Press Ctrl+C to stop.\n")
    log_level = "info" if getattr(args, "verbose", False) else "warning"
    try:
        uvicorn.run(app, host=host, port=port, log_level=log_level)
    except OSError as exc:
        raise SystemExit(
            f"Failed to bind {host}:{port} — {exc}. "
            "Another process may already own the port (run "
            "'lsof -ti :{port}') or you may need a different --port."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kalshi Sports Trading Bot — System 1 (2B + Baseline)"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the trading bot")
    run_p.add_argument(
        "--mode",
        choices=["alerts", "paper", "live_dry", "live"],
        help="Trading mode (overrides TRADING_MODE env / config)",
    )
    run_p.set_defaults(func=cmd_run)

    status_p = sub.add_parser("status", help="Show positions and PnL")
    status_p.add_argument("--mode", choices=["alerts", "paper", "live_dry", "live"])
    status_p.set_defaults(func=cmd_status)

    markets_p = sub.add_parser("markets", help="List qualifying markets")
    markets_p.set_defaults(func=cmd_markets)

    inspect_p = sub.add_parser(
        "inspect",
        help="Dump a single market's raw fields + live-state classification",
    )
    inspect_p.add_argument("ticker", help="Full Kalshi market ticker (e.g. KXATPMATCH-26MAY25SINTAB-SIN)")
    inspect_p.set_defaults(func=cmd_inspect)

    close_p = sub.add_parser(
        "close",
        help="Manually close one or all open paper positions (records EXIT trade)",
    )
    close_p.add_argument(
        "--ticker",
        default=None,
        help="Substring filter; leave blank to close ALL open positions",
    )
    close_p.set_defaults(func=cmd_close)

    reset_p = sub.add_parser(
        "reset",
        help="Wipe all trade/position/signal/learning history and reset paper bankroll",
    )
    reset_p.add_argument(
        "--bankroll", type=float, default=None,
        help="New initial bankroll (e.g. 1000). Omit to keep current.",
    )
    reset_p.add_argument(
        "--yes", action="store_true",
        help="Skip the 'type reset to confirm' prompt (for scripts)",
    )
    reset_p.set_defaults(func=cmd_reset)

    discover_p = sub.add_parser(
        "discover",
        help="Search ALL open Kalshi markets/series by keywords (find unknown series tickers)",
    )
    discover_p.add_argument(
        "keywords",
        nargs="*",
        help="Keywords (e.g. 'kokkinakis' or 'french open'). Omit with --series-only to list all sports series.",
    )
    discover_p.add_argument(
        "--max-scan", type=int, default=5000, help="Max markets to page through (default 5000)"
    )
    discover_p.add_argument(
        "--limit", type=int, default=60, help="Max rows to print (default 60)"
    )
    discover_p.add_argument(
        "--match",
        choices=["any", "all"],
        default="any",
        help="ANY keyword matches (default) or ALL keywords must match",
    )
    discover_p.add_argument(
        "--series-only",
        action="store_true",
        help="Use /series endpoint instead of scanning markets (faster, but less detail)",
    )
    discover_p.add_argument(
        "--include-parlays",
        action="store_true",
        help="Include KXMVE / multi-leg / combo markets (bot never trades these; off by default)",
    )
    discover_p.add_argument(
        "--series",
        nargs="+",
        help=(
            "Restrict to one or more Kalshi series tickers server-side (avoids parlay flood). "
            "e.g. --series KXATPMATCH KXATPGAME KXTENNISGRANDSLAM"
        ),
    )
    discover_p.set_defaults(func=cmd_discover)

    dash_p = sub.add_parser("dashboard", help="Start web dashboard")
    dash_p.add_argument("--host", default=None, help="Bind host (default 127.0.0.1)")
    dash_p.add_argument("--port", type=int, default=None, help="Bind port (default 8080)")
    dash_p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show uvicorn info-level logs (helpful for debugging startup issues)",
    )
    dash_p.set_defaults(func=cmd_dashboard)

    bm_p = sub.add_parser(
        "baseline-monitor",
        help="Live baseline chart — game-start reference line + price tracking",
    )
    bm_p.add_argument("--ticker", help="Kalshi market ticker")
    bm_p.add_argument(
        "--sport",
        choices=["nba", "ncaab", "wnba", "atp", "wta"],
        help="Sport filter for --list",
    )
    bm_p.add_argument("--list", dest="list_markets", action="store_true", help="List active markets")
    bm_p.add_argument("--side", choices=["yes", "no"], default="yes")
    bm_p.add_argument("--interval", type=float, default=None, help="Poll seconds (default 8)")
    bm_p.add_argument("--output", default=None, help="HTML chart path (default data/baseline_chart.html)")
    bm_p.add_argument("--display", choices=["html", "matplotlib"], default=None)
    bm_p.add_argument("--no-2b-alerts", action="store_true")
    bm_p.add_argument("--open", dest="open_browser", action="store_true", help="Open chart in browser")
    bm_p.set_defaults(func=cmd_baseline_monitor)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
