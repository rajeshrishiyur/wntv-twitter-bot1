# Kalshi Sports Trading Bot

A Python trading bot for [Kalshi](https://kalshi.com) sports markets (**NBA men's pro basketball**, **ATP men's tennis**, and **IPL cricket**), implementing **System 1** — a baseline + 2B (double bottom) + bull flag technical analysis strategy.

## Features

- **Three trading modes** (switch via config, env var, or CLI):
  - `alerts` — detect signals, log/notify, no orders
  - `paper` — simulate trades against live Kalshi prices, track PnL
  - `live` — place real orders via Kalshi API (requires explicit opt-in)
- **Web dashboard** — local UI for bankroll, PnL, positions, trades, and signals
- **Sports filter** — NBA (men's pro), ATP tennis, and IPL cricket; excludes WNBA, NCAA, WTA, WPL, etc.
- **Volume filter** — monitors markets with estimated volume > **$2,000,000**
- **Demo/sandbox by default** — production requires `KALSHI_ENV=prod`
- **Pattern detection** — 2B double bottom, bull flag, symmetric bearish logic
- **System 1 strategy** — baseline at game start, entry on breakout, std-dev exit

## Quick Start

### 1. Prerequisites

- Python 3.10+
- Kalshi account with API key ([Profile → API Keys](https://kalshi.com/account/profile))

### 2. Install

```bash
cd ~/kalshi-sports-bot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3. Configure credentials

Edit `.env`:

```bash
KALSHI_API_KEY=your-api-key-id
KALSHI_PRIVATE_KEY_PATH=~/.kalshi/private_key.pem
KALSHI_ENV=demo          # demo (default) or prod
TRADING_MODE=paper       # alerts | paper | live
LIVE_ENABLED=false       # must be true for live trading
```

Save your RSA private key (downloaded when creating the API key) to the path above.

### 4. Run (everything from the UI)

```bash
cd "/Users/rajeshchandrasekaran/rajesh kalshi"
source .venv/bin/activate
python main.py dashboard
# → http://127.0.0.1:8080
```

## Ready to Run (Paper Trading)

1. **Copy and fill credentials** — `.env` with `KALSHI_API_KEY`, `KALSHI_PRIVATE_KEY_PATH`, `KALSHI_ENV=demo`, `TRADING_MODE=paper`
2. **Start dashboard + bot control**:
   ```bash
   cd "/Users/rajeshchandrasekaran/rajesh kalshi"
   source .venv/bin/activate
   python main.py dashboard
   ```
3. Open **http://127.0.0.1:8080** → **Bot Control** → **Start Bot** (paper mode default)
4. Watch **Signals** (pattern log + learning stats) and **Positions** (paper fills)

**CLI-only paper bot** (no dashboard):
```bash
python main.py run --mode paper
```

Risk defaults in `config.yaml` are tuned for ~$93 bankroll: 1.5% per trade, 2 contracts max, $10 daily loss cap, $28 exposure, 8% stop, 20% reserve.

From the dashboard you can:

- **Start / stop the bot** (Bot Control page) — no separate terminal needed
- **Switch modes** (`alerts` / `paper` / `live`) from the Dashboard or Bot Control
- **Browse qualifying NBA/ATP/IPL markets** with volume filter
- **View positions, trade history, and signal log**
- **Test Kalshi API connection** (Settings page)

CLI commands are still available for scripting:

```bash
python main.py markets          # list markets (CLI)
python main.py run --mode paper # run bot without dashboard
python main.py status           # JSON status dump
```

### Baseline monitor (standalone chart)

Watch a single market with a **game-start baseline** (first observed price) and a live chart — similar to Kazonomics reference lines on Kalshi win-probability charts.

```bash
# List active ATP game markets, then pick a ticker
python main.py baseline-monitor --sport atp --list

# Monitor YES side (default), poll every 8s, write auto-refresh HTML
python main.py baseline-monitor --ticker KXATPMATCH-26MAY25PLAYERA-YES --side yes --open

# Same via script entrypoint
python scripts/baseline_monitor.py --ticker KXNBAGAME-26MAY25TEAMA --interval 10
```

Output:

- **Terminal** — each poll prints current price, baseline, and % above/below baseline; optional **2B pattern** alerts
- **HTML** — `data/baseline_chart.html` (gold baseline for YES, purple for NO) with meta-refresh; open in a browser tab
- **matplotlib** — `python main.py baseline-monitor --ticker ... --display matplotlib` (requires `pip install matplotlib`)

Uses the same `.env` Kalshi credentials as the bot. Baseline is set on the **first price** when monitoring starts (same rule as System 1).

Optional env vars:

```bash
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=8080
DASHBOARD_REFRESH_SECONDS=5
```

## Dashboard

Single command: `python main.py dashboard` — then open http://127.0.0.1:8080

| Page | What you can do |
|------|-----------------|
| **Dashboard** | Bankroll, P&L, exposure, open positions, recent trades & signals; mode toggle; auto-refresh every 5s |
| **Markets** | List qualifying NBA/ATP/IPL markets (volume filter); YES/NO prices; refresh on demand |
| **Positions** | Full open positions + trade history with ticker/mode/action filters |
| **Signals** | Signal log with pattern type (2B, bull flag, etc.) and filters |
| **Bot Control** | Start/stop bot, view uptime & last scan time, switch mode |
| **Settings** | Connection status, demo/prod env, API key setup instructions, test connection |

**Security:** API keys stay in `.env` on disk — the browser only shows connection status (configured/missing), never secrets.

**Live mode:** Requires confirmation dialog in UI **and** `LIVE_ENABLED=true` in `.env`.

## Trading Mode Toggle

Switch from the **Dashboard** or **Bot Control** UI, or via CLI/env/config.

Priority (highest first):

1. UI selection (persisted to SQLite)
2. CLI flag: `--mode alerts|paper|live`
3. Environment: `TRADING_MODE=paper`
4. Config: `config.yaml` → `trading.mode`

Changing mode while the bot is running automatically restarts the engine with the new mode.

**Safety defaults:**
- Demo API environment (`KALSHI_ENV=demo`)
- Paper mode (`TRADING_MODE=paper`)
- Live mode blocked unless `LIVE_ENABLED=true`

## Sport Filter

Only these markets are scanned:

| Sport | Included | Excluded |
|-------|----------|----------|
| **NBA** | `KXNBA`, `KXNBAGAME` series; "NBA" in title | WNBA, NCAA, college, G-League, Euroleague |
| **ATP** | `KXATP*` series; "ATP" in title | WTA, women, Challenger, doubles |
| **IPL** | `KXIPL`, `KXIPLGAME` series; "IPL" in title | WPL, Big Bash, PSL, CPL, Test cricket |

Filtered markets are logged with the reason (e.g. `Sport filter: KXWNBA-1 — excluded: wnba/ncaa/college/other basketball`).

Configure in `config.yaml`:

```yaml
markets:
  sports:
    - nba
    - atp
    - ipl
```

## Strategy: System 1

### Baseline
When a market is first observed (proxy for game start), the bot records the initial YES price as the **baseline** reference.

### Above Baseline (bullish)
1. Monitor for **bull flag** or **2B (double bottom)** patterns
2. **Enter long** when price breaks out of consolidation and stays above baseline
3. **Exit** when price moves 1 standard deviation below entry (rolling window)

### Below Baseline (reversal)
1. When price drops below baseline, watch for **2B pattern**
2. **Enter long** on recovery above baseline after 2B breakout
3. **Exit** via std-dev rule or reversed conditions

### Bearish (symmetric)
Double-top breakdown below baseline generates **ENTER_SHORT** (buy NO) signals.

## Configuration

Edit `config.yaml`:

| Section | Key | Description |
|---------|-----|-------------|
| `markets.sports` | nba, atp, ipl | Allowed sports |
| `markets.min_volume_dollars` | 2000000 | Volume threshold |
| `trading.initial_bankroll` | 1000.0 | Paper starting balance |
| `data.trading_db_path` | data/trading.db | Dashboard / PnL database |
| `strategy.system1.std_dev_window` | 20 | Rolling window for exit std dev |
| `patterns.double_bottom.*` | | 2B detection thresholds |
| `patterns.bull_flag.*` | | Bull flag detection thresholds |
| `skip_filters.*` | | Pre-entry skip rules (miracle %, resistance, failed flag) |
| `risk.*` | | Position sizing, daily loss, exposure caps |

## Project Structure

```
kalshi-sports-bot/
├── main.py              # CLI entry point (run, status, markets, dashboard, baseline-monitor)
├── scripts/             # Standalone tools (baseline_monitor.py)
├── config.yaml          # Strategy and filter settings
├── .env.example         # Environment variable template
├── src/
│   ├── kalshi/          # API client + RSA auth
│   ├── markets/         # Scanner + baseline tracker
│   ├── strategy/        # Patterns, System 1, signals
│   ├── trading/         # Engine, paper/live/alerts brokers
│   ├── data/            # Price history + trading SQLite store
│   ├── dashboard/       # FastAPI web UI
│   └── utils/           # Logging
└── tests/               # Unit tests
```

## Kalshi API

Uses [Kalshi Trade API v2](https://docs.kalshi.com):

| Environment | REST Base URL |
|-------------|---------------|
| Demo | `https://external-api.demo.kalshi.co/trade-api/v2` |
| Production | `https://external-api.kalshi.com/trade-api/v2` |

Authentication: RSA-PSS SHA-256 signed requests with headers:
- `KALSHI-ACCESS-KEY`
- `KALSHI-ACCESS-TIMESTAMP`
- `KALSHI-ACCESS-SIGNATURE`

## Tests

```bash
pytest -v
```

## Risk Disclaimer

This software is for educational purposes. Trading prediction markets involves financial risk. Always start with **demo + paper mode**. The authors are not responsible for trading losses.

## License

MIT
