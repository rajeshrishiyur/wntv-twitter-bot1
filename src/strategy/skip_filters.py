"""Kazonomics 'dick rules' — skip filters applied before entry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SkipFilterConfig:
    """Configurable thresholds for pre-entry skip filters."""

    miracle_price_threshold: float = 0.15   # skip YES if price < this (underdog miracle)
    max_entry_price_pct: float = 0.70        # skip YES if price >= this (dominant favorite, thin upside)
    miracle_action: str = "skip"  # skip | size_down
    miracle_size_multiplier: float = 0.5
    resistance_lookback_ticks: int = 20
    resistance_touch_tolerance_pct: float = 0.005
    min_resistance_tests_to_skip: int = 3
    breakout_confirm_pct: float = 0.005
    strong_start_ticks: int = 20
    failed_flag_skip_ticks: int = 25

    @classmethod
    def from_dict(cls, data: dict) -> SkipFilterConfig:
        if not data:
            return cls()
        return cls(
            miracle_price_threshold=float(data.get("miracle_price_threshold", 0.15)),
            max_entry_price_pct=float(data.get("max_entry_price_pct", 0.70)),
            miracle_action=str(data.get("miracle_action", "skip")),
            miracle_size_multiplier=float(data.get("miracle_size_multiplier", 0.5)),
            resistance_lookback_ticks=int(data.get("resistance_lookback_ticks", 20)),
            resistance_touch_tolerance_pct=float(
                data.get("resistance_touch_tolerance_pct", 0.005)
            ),
            min_resistance_tests_to_skip=int(data.get("min_resistance_tests_to_skip", 3)),
            breakout_confirm_pct=float(data.get("breakout_confirm_pct", 0.005)),
            strong_start_ticks=int(data.get("strong_start_ticks", 20)),
            failed_flag_skip_ticks=int(data.get("failed_flag_skip_ticks", 25)),
        )


@dataclass
class SkipState:
    """Per-side tracking for resistance tests and failed flag detection."""

    tick_count: int = 0
    resistance_level: Optional[float] = None
    resistance_tests: int = 0
    resistance_broken: bool = False
    at_resistance: bool = False
    bull_flag_first_seen_tick: Optional[int] = None
    bull_flag_confirmed: bool = False
    last_skip_reason: Optional[str] = None


BREAKOUT_PATTERNS = frozenset(
    {"channel_breakout", "wedge_breakout", "bull_flag", "momentum"}
)


def update_skip_state(
    state: SkipState,
    prices: list[float],
    current: float,
    config: SkipFilterConfig,
) -> None:
    """Update resistance touch counts each evaluation tick."""
    state.tick_count += 1

    lookback = min(config.resistance_lookback_ticks, len(prices))
    if lookback < 3:
        return

    window = prices[-lookback:-1]
    if not window:
        return

    resistance = max(window)
    if resistance <= 0:
        return

    state.resistance_level = resistance
    breakout_level = resistance * (1 + config.breakout_confirm_pct)

    if current >= breakout_level:
        state.resistance_broken = True
        state.at_resistance = False
        return

    tolerance = max(resistance * config.resistance_touch_tolerance_pct, 0.001)
    near_resistance = resistance - tolerance <= current < breakout_level

    if near_resistance and not state.at_resistance:
        state.resistance_tests += 1
        state.at_resistance = True
    elif not near_resistance:
        state.at_resistance = False


def note_bull_flag(state: SkipState, *, forming: bool, confirmed: bool) -> None:
    """Track bull flag lifecycle for failed-breakout skip rule."""
    if forming and state.bull_flag_first_seen_tick is None:
        state.bull_flag_first_seen_tick = state.tick_count
    if confirmed:
        state.bull_flag_confirmed = True


@dataclass
class SkipDecision:
    skip: bool
    reason: str = ""
    size_multiplier: float = 1.0


def check_entry_skip(
    state: SkipState,
    current: float,
    pattern_type: str,
    config: SkipFilterConfig,
) -> SkipDecision:
    """
    Return skip=True when a Kazonomics safety rule blocks entry.
    Reasons are prefixed with 'dick rule:' for signal log clarity.
    """
    if current < config.miracle_price_threshold:
        if config.miracle_action == "size_down":
            return SkipDecision(
                skip=False,
                reason="dick rule: miracle % — sizing down",
                size_multiplier=config.miracle_size_multiplier,
            )
        return SkipDecision(
            skip=True,
            reason=(
                f"dick rule: miracle % / low probability "
                f"(price {current:.1%} below {config.miracle_price_threshold:.0%} threshold)"
            ),
        )

    # Don't buy a near-certain winner — upside too thin relative to downside.
    # max_entry_price_pct is configured independently (default 70¢) so it can
    # be tuned without touching the miracle threshold.
    if current >= config.max_entry_price_pct:
        return SkipDecision(
            skip=True,
            reason=(
                f"dick rule: thin upside / dominant favorite "
                f"(price {current:.1%} >= max {config.max_entry_price_pct:.0%} — only "
                f"{1.0 - current:.1%} upside remaining)"
            ),
        )

    if pattern_type in BREAKOUT_PATTERNS:
        if (
            state.resistance_tests >= config.min_resistance_tests_to_skip
            and not state.resistance_broken
        ):
            return SkipDecision(
                skip=True,
                reason=(
                    f"dick rule: stuck at resistance "
                    f"({state.resistance_tests} tests without confirmed break)"
                ),
            )

    if pattern_type == "bull_flag":
        if state.bull_flag_first_seen_tick is not None and not state.bull_flag_confirmed:
            ticks_waiting = state.tick_count - state.bull_flag_first_seen_tick
            if ticks_waiting >= config.failed_flag_skip_ticks:
                return SkipDecision(
                    skip=True,
                    reason=(
                        "dick rule: failed breakout / no strong start "
                        "(bull flag never broke resistance)"
                    ),
                )

        if (
            state.tick_count <= config.strong_start_ticks
            and state.bull_flag_first_seen_tick is not None
            and not state.bull_flag_confirmed
        ):
            return SkipDecision(
                skip=True,
                reason=(
                    "dick rule: failed breakout / no strong start "
                    f"(never broke open in first {config.strong_start_ticks} ticks)"
                ),
            )

    return SkipDecision(skip=False)


def should_emit_skip_watch(state: SkipState, reason: str) -> bool:
    """Debounce WATCH skip logs — emit when reason changes."""
    if reason == state.last_skip_reason:
        return False
    state.last_skip_reason = reason
    return True
