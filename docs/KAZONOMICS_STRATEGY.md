# Kazonomics Strategy (Encoded Rules)

This document describes how the Kalshi sports bot encodes the chart-reading methodology from Kazonomics-style sports trading screenshots.

## Core Concepts

### 1. Baseline + 2B Reversal (Highest Priority Entry)

- **Baseline**: Set when the bot first observes a market price (yellow horizontal line on charts).
- **2B (Double Bottom)**: Price dips below baseline, forms two similar lows with a bounce (neckline), then breaks neckline.
- **Entry trigger**: Price crosses **back above baseline** after a confirmed 2B below baseline — the "green circle" moment.
- **Pattern tag**: `double_bottom_baseline_cross`

Above baseline, a confirmed 2B breakout also triggers entry (`double_bottom`).

### 2. Channel / Wedge Breakout

- Draw a parallel channel around recent price action (local highs/lows with similar slopes).
- **Entry**: Breakout above the upper channel bound (momentum continuation).
- Yellow projected line on charts ≈ expected breakout path above channel high.
- **Pattern tag**: `channel_breakout`
- Optional wedge detection (`detect_wedge_breakout`) for converging trendlines.

### 3. Bull Flag / Consolidation Breakout

- Sharp upward flagpole, then tight consolidation channel (shallow retrace).
- **Entry**: Breakout above consolidation high while price remains above baseline.
- **Pattern tag**: `bull_flag`

### 4. Momentum / "Rocketing to Top"

- Strong sustained upward slope over multiple ticks — team "quietly rocketing" into the game.
- Linear regression slope must exceed `min_slope_pct` threshold.
- **Pattern tag**: `momentum`
- `compare_momentum_slopes()` available for dual-market comparison when both sides are tracked.

### 5. Support / Resistance

- Baseline acts as primary S/R level.
- Prior swing highs/lows inform channel bounds and 2B neckline levels.
- Hard stop-loss (8% default) and std-dev exit protect against live-game adverse flips.

## Signal Priority (Above Baseline)

1. Baseline cross after 2B below baseline (handled first, returns immediately)
2. Channel breakout
3. 2B above baseline
4. Bull flag
5. Momentum

## Scenario Awareness (Documented, Not Live API)

These scenarios inform watch/exit behavior and sizing philosophy:

| Scenario | Behavior |
|----------|----------|
| Slow start | Price may dip to support (baseline) then recover — watch for 2B |
| Underdog early lead | Temporary probability flip — wait for 2B recovery above baseline |
| Miracle % comeback | Low probability — avoid or size down (high implied vol) |
| Live game flip | Probability can shift dramatically — hard stop and quick exit critical |

## Volume Conviction

- High-volume markets ($500K+ configured, screenshots show $6M–$125M) produce more reliable signals.
- `min_volume_dollars` filter in scanner enforces minimum liquidity.

## Learning Loop

Every closed trade records a **signal outcome** in SQLite:

| Field | Description |
|-------|-------------|
| `signal_id` | Links to entry signal |
| `pattern_type` | Which pattern triggered entry |
| `sport` | nba, atp, ipl (from ticker) |
| `entry_price` / `exit_price` | Fill prices |
| `pnl` | Realized profit/loss |
| `outcome` | win / loss / breakeven |

### Stats API

- `GET /api/learning/stats` — win rate, total P&L, avg P&L by pattern and sport, plus active gate thresholds
- Dashboard **Signals** page shows Pattern Learning table and the gate status line

### Learning Gate (auto-skip / boost)

The `LearningGate` (`src/trading/learning_gate.py`) consults `signal_outcomes` on every entry and runs **before** risk sizing in both paper and live brokers:

| Pattern × sport history | Action |
|--------------------------|--------|
| Fewer than `min_samples` trades (default 10) | Allow at 1.0x |
| Win rate **<** `skip_threshold` (default 40%) | **Block entry** — log `WATCH` with `learning gate: AUTO-SKIP …` |
| Win rate **≥** `boost_threshold` (default 60%) | Allow at `boost_multiplier` (default 1.25x), capped by `RiskManager.max_contracts_per_order` |
| Anything between | Allow at 1.0x |

Disable via `learning.enabled: false` in `config.yaml`. Boosts never bypass the risk manager's contract cap, exposure cap, daily-loss halt, or slippage guard.

## Exit Rules

- **Hard stop**: 8% adverse move from entry (configurable via `risk.stop_loss_pct`)
- **Std-dev exit**: Price moves 1σ against entry (rolling window)
- Exits tag `pattern_type` from the entry pattern for learning attribution

## Skip Filters ("Dick Rules")

Applied **before every entry** in `src/strategy/skip_filters.py`. Blocked entries emit a `WATCH` signal with reason `dick rule: ...` (logged once per reason until conditions change).

| Rule | Behavior |
|------|----------|
| **Miracle % / low probability** | Skip when price below ~15% (configurable) — comeback scenarios too risky for small bankroll |
| **Stuck at resistance** | After N touches of local high without breakout, skip channel/wedge/bull flag/momentum entries |
| **Failed breakout / no strong start** | Bull flag seen but never confirmed within N ticks — skip (Bears vs Lions pattern) |
| **Strong start window** | Early bull flag that never broke open in first N ticks — skip |
| **Slippage guard** | Enforced in `RiskManager.check_entry` (2% max) |
| **Volume conviction** | Enforced in `MarketScanner` via `min_volume_dollars` |

Configure in `config.yaml` under `skip_filters:`.

## Configuration

Pattern parameters live in `config.yaml` under `patterns:`:

- `double_bottom` — 2B detection
- `bull_flag` — flag consolidation
- `channel` — parallel channel breakout
- `wedge` — converging wedge (optional)
- `momentum` — slope trend detection
