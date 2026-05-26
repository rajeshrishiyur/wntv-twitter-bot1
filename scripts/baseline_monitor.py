#!/usr/bin/env python3
"""
Live baseline monitor — draw game-start reference line and track price vs baseline.

Usage:
  python main.py baseline-monitor --ticker KXATPMATCH-... --side yes
  python main.py baseline-monitor --sport atp --list
  python scripts/baseline_monitor.py --ticker KXNBAGAME-... --interval 8
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from src.data.price_store import PriceStore
from src.kalshi.client import KalshiClient
from src.markets.baseline import BaselineRecord, BaselineTracker, format_vs_baseline
from src.markets.scanner import MarketScanner
from src.strategy.patterns import detect_double_bottom

logger = logging.getLogger(__name__)

BASELINE_COLORS = {"yes": "#FFD700", "no": "#9B59B6"}
PRICE_LINE_COLOR = "#2E86DE"


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def extract_mid_price(market: dict[str, Any], side: str = "yes") -> float:
    """Mid price for YES or NO from Kalshi market payload."""
    side = side.lower()
    yes_bid = _parse_float(market.get("yes_bid_dollars"))
    yes_ask = _parse_float(market.get("yes_ask_dollars"))
    last = _parse_float(market.get("last_price_dollars"))

    if side == "yes":
        if yes_bid and yes_ask:
            return (yes_bid + yes_ask) / 2
        return last or yes_ask or yes_bid or 0.0

    no_bid = 1.0 - yes_ask if yes_ask else 0.0
    no_ask = 1.0 - yes_bid if yes_bid else 0.0
    if no_bid and no_ask:
        return (no_bid + no_ask) / 2
    return (1.0 - last) if last else 0.0


@dataclass
class MonitorState:
    ticker: str
    side: str
    title: str
    baseline: BaselineRecord
    store: PriceStore
    last_2b_alert_at: float = 0.0
    alert_cooldown_seconds: float = 120.0
    pattern_params: dict[str, Any] = field(default_factory=dict)


def build_html_chart(
    state: MonitorState,
    *,
    refresh_seconds: int,
    output_path: Path,
) -> None:
    """Write auto-refreshing HTML chart with price line and horizontal baseline."""
    ticks = state.store.get_ticks(state.ticker)
    if not ticks:
        return

    baseline_pct = state.baseline.baseline_price * 100.0
    prices_pct = [t.price * 100.0 for t in ticks]
    t0 = ticks[0].timestamp
    minutes = [(t.timestamp - t0) / 60.0 for t in ticks]
    current = ticks[-1].price
    delta = format_vs_baseline(current, state.baseline.baseline_price)
    color = BASELINE_COLORS.get(state.side, "#FFD700")

    width, height = 900, 420
    pad_l, pad_r, pad_t, pad_b = 56, 24, 48, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    y_min = max(0.0, min(prices_pct + [baseline_pct]) - 5)
    y_max = min(100.0, max(prices_pct + [baseline_pct]) + 5)
    if y_max - y_min < 10:
        mid = (y_max + y_min) / 2
        y_min, y_max = max(0, mid - 10), min(100, mid + 10)
    x_max = max(minutes) if minutes else 1.0
    if x_max < 1:
        x_max = 1.0

    def sx(x: float) -> float:
        return pad_l + (x / x_max) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h

    points = " ".join(f"{sx(minutes[i]):.1f},{sy(prices_pct[i]):.1f}" for i in range(len(ticks)))
    baseline_y = sy(baseline_pct)
    y_ticks = [y_min, (y_min + y_max) / 2, y_max]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta http-equiv="refresh" content="{refresh_seconds}"/>
  <title>Baseline Monitor — {state.ticker}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f1117; color: #e8eaed; margin: 1.5rem; }}
    h1 {{ font-size: 1.25rem; margin: 0 0 0.25rem; }}
    .meta {{ color: #9aa0a6; font-size: 0.9rem; margin-bottom: 1rem; }}
    .delta {{ font-size: 1.1rem; margin: 0.5rem 0 1rem; }}
    .legend {{ display: flex; gap: 1.5rem; font-size: 0.85rem; margin-top: 0.75rem; }}
    .swatch {{ display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 6px; }}
    svg {{ background: #1a1d27; border-radius: 8px; max-width: 100%; }}
    .grid {{ stroke: #2a2f3d; stroke-width: 1; }}
    .axis {{ fill: #9aa0a6; font-size: 11px; }}
  </style>
</head>
<body>
  <h1>{state.title or state.ticker}</h1>
  <div class="meta">{state.ticker} · {state.side.upper()} · updated {datetime.now().strftime("%H:%M:%S")}</div>
  <div class="delta">{delta}</div>
  <svg viewBox="0 0 {width} {height}" width="{width}" height="{height}">
    <line class="grid" x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}"/>
    <line class="grid" x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}"/>
"""

    for yt in y_ticks:
        yy = sy(yt)
        html += f'    <line class="grid" x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}"/>\n'
        html += f'    <text class="axis" x="8" y="{yy + 4:.1f}">{yt:.0f}%</text>\n'

    html += f"""    <line x1="{pad_l}" y1="{baseline_y:.1f}" x2="{pad_l + plot_w}" y2="{baseline_y:.1f}"
          stroke="{color}" stroke-width="2.5" stroke-dasharray="6,4"/>
    <text class="axis" x="{pad_l + plot_w - 120}" y="{baseline_y - 6:.1f}" fill="{color}">
      Baseline {baseline_pct:.1f}%
    </text>
    <polyline fill="none" stroke="{PRICE_LINE_COLOR}" stroke-width="2.5" points="{points}"/>
    <circle cx="{sx(minutes[-1]):.1f}" cy="{sy(prices_pct[-1]):.1f}" r="5" fill="{PRICE_LINE_COLOR}"/>
  </svg>
  <div class="legend">
    <span><span class="swatch" style="background:{PRICE_LINE_COLOR}"></span>Live {state.side.upper()} price</span>
    <span><span class="swatch" style="background:{color}"></span>Game-start baseline</span>
  </div>
  <p class="meta">Auto-refresh every {refresh_seconds}s · {len(ticks)} ticks</p>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


def try_matplotlib_update(state: MonitorState) -> bool:
    """Optional live matplotlib window (requires matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    ticks = state.store.get_ticks(state.ticker)
    if not ticks:
        return True

    minutes = [(t.timestamp - ticks[0].timestamp) / 60.0 for t in ticks]
    prices = [t.price * 100 for t in ticks]
    baseline_pct = state.baseline.baseline_price * 100
    color = BASELINE_COLORS.get(state.side, "#FFD700")

    plt.clf()
    plt.style.use("dark_background")
    plt.plot(minutes, prices, color=PRICE_LINE_COLOR, linewidth=2, label=f"{state.side.upper()} price")
    plt.axhline(baseline_pct, color=color, linestyle="--", linewidth=2, label="Baseline")
    plt.ylabel("Win probability (%)")
    plt.xlabel("Minutes since watch start")
    plt.title(f"{state.ticker}\n{format_vs_baseline(ticks[-1].price, state.baseline.baseline_price)}")
    plt.legend(loc="upper right")
    plt.ylim(max(0, min(prices + [baseline_pct]) - 8), min(100, max(prices + [baseline_pct]) + 8))
    plt.tight_layout()
    plt.pause(0.01)
    return True


def check_2b_alert(state: MonitorState) -> Optional[str]:
    """Return alert message if 2B pattern detected (terminal only)."""
    prices = state.store.get_prices(state.ticker)
    timestamps = state.store.get_timestamps(state.ticker)
    if len(prices) < state.pattern_params.get("min_ticks_between_bottoms", 3) + 5:
        return None
    pattern = detect_double_bottom(prices, timestamps, state.pattern_params)
    if not pattern or not pattern.confirmed:
        return None
    now = time.time()
    if now - state.last_2b_alert_at < state.alert_cooldown_seconds:
        return None
    state.last_2b_alert_at = now
    rel = "below" if prices[-1] < state.baseline.baseline_price else "near/above"
    return (
        f"2B detected ({rel} baseline) — lows {pattern.first_low:.1%}/{pattern.second_low:.1%}, "
        f"neckline {pattern.neckline:.1%}"
    )


def _build_client(config: dict) -> KalshiClient:
    import os

    api_key = os.getenv("KALSHI_API_KEY", "")
    key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH", "")
    env = os.getenv("KALSHI_ENV") or config.get("kalshi", {}).get("env", "demo")
    if not api_key or not key_path:
        raise SystemExit(
            "Missing KALSHI_API_KEY or KALSHI_PRIVATE_KEY_PATH. "
            "Copy .env.example to .env and fill in your credentials."
        )
    return KalshiClient(api_key_id=api_key, private_key_path=key_path, env=env)


def _load_config(path: str) -> dict:
    import yaml

    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open() as f:
        return yaml.safe_load(f)


def list_active_markets(config: dict, sport: str) -> list[Any]:
    client = _build_client(config)
    market_cfg = config.get("markets", {})
    allowed = [sport.lower()]
    scanner = MarketScanner(
        client=client,
        allowed_sports=allowed,
        min_volume_dollars=market_cfg.get("min_volume_dollars", 0),
        status=market_cfg.get("status", "open"),
        series_tickers=market_cfg.get("series_tickers"),
        max_pages_per_series=market_cfg.get("max_pages_per_series", 3),
        page_size=market_cfg.get("page_size", 50),
        page_delay_seconds=market_cfg.get("page_delay_seconds", 0.6),
    )
    return scanner.scan(limit=market_cfg.get("scan_limit", 50))


def run_monitor_loop(
    client: KalshiClient,
    ticker: str,
    side: str,
    *,
    interval: float,
    output_html: Path,
    display: str,
    alert_2b: bool,
    pattern_params: dict[str, Any],
    max_ticks: int,
) -> None:
    """Poll Kalshi, set baseline on first price, update chart."""
    store = PriceStore(max_ticks_in_memory=max_ticks)
    tracker = BaselineTracker()
    matplotlib_fig = None

    if display == "matplotlib":
        try:
            import matplotlib.pyplot as plt

            plt.ion()
            matplotlib_fig = plt.figure(figsize=(10, 5))
        except ImportError:
            print("matplotlib not installed — falling back to HTML chart.")
            display = "html"

    print(f"Watching {ticker} ({side.upper()}) — poll every {interval:.0f}s")
    print(f"Chart: {output_html}")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            resp = client.get_market(ticker)
            market = resp.get("market", resp)
            price = extract_mid_price(market, side)
            title = market.get("title") or market.get("yes_sub_title") or ticker

            if price <= 0:
                logger.warning("No price for %s — skipping tick", ticker)
                time.sleep(interval)
                continue

            record = tracker.ensure_from_price(ticker, side, price, title)
            store.add(ticker, price)

            state = MonitorState(
                ticker=ticker,
                side=side,
                title=title,
                baseline=record,
                store=store,
                pattern_params=pattern_params,
            )

            delta = format_vs_baseline(price, record.baseline_price)
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {price:.1%}  baseline {record.baseline_price:.1%}  ({delta})")

            if alert_2b:
                msg = check_2b_alert(state)
                if msg:
                    print(f"  >>> ALERT: {msg}")

            if display == "html":
                build_html_chart(state, refresh_seconds=int(interval), output_path=output_html)
            elif display == "matplotlib" and matplotlib_fig is not None:
                try_matplotlib_update(state)

            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStopped.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live baseline monitor — game-start reference line + price tracking"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--ticker", help="Kalshi market ticker (required unless --list)")
    parser.add_argument("--sport", choices=["nba", "atp", "ipl"], help="Pick market when listing")
    parser.add_argument("--side", choices=["yes", "no"], default="yes", help="Contract side")
    parser.add_argument("--list", action="store_true", help="List active markets for --sport")
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Poll interval seconds (default from config or 8)",
    )
    parser.add_argument(
        "--output",
        default="data/baseline_chart.html",
        help="HTML chart output path",
    )
    parser.add_argument(
        "--display",
        choices=["html", "matplotlib"],
        default="html",
        help="html = auto-refresh file; matplotlib = live window",
    )
    parser.add_argument("--no-2b-alerts", action="store_true", help="Disable 2B terminal alerts")
    parser.add_argument("--open", action="store_true", help="Open HTML chart in browser on start")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    load_dotenv(ROOT / ".env")
    args = build_arg_parser().parse_args(argv)
    config = _load_config(args.config)

    log_level = config.get("logging", {}).get("level", "INFO")
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO))

    if args.list:
        if not args.sport:
            raise SystemExit("--list requires --sport nba|atp|ipl")
        markets = list_active_markets(config, args.sport)
        if not markets:
            print(f"No active {args.sport.upper()} markets found.")
            return
        print(f"{'TICKER':<32} {'LAST':>8}  TITLE")
        print("-" * 72)
        for m in markets:
            print(f"{m.ticker:<32} {m.last_price:>8.4f}  {m.title[:36]}")
        print(f"\nTotal: {len(markets)} — run with --ticker <TICKER>")
        return

    ticker = args.ticker
    if not ticker:
        raise SystemExit("Provide --ticker or use --sport <sport> --list to pick a market.")

    interval = args.interval or config.get("trading", {}).get("poll_interval_seconds", 8)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output

    pattern_params = config.get("patterns", {}).get("double_bottom", {})
    client = _build_client(config)

    if args.open and args.display == "html":
        webbrowser.open(output.as_uri())

    run_monitor_loop(
        client,
        ticker,
        args.side,
        interval=float(interval),
        output_html=output,
        display=args.display,
        alert_2b=not args.no_2b_alerts,
        pattern_params=pattern_params,
        max_ticks=config.get("data", {}).get("max_ticks_in_memory", 500),
    )


if __name__ == "__main__":
    main()
