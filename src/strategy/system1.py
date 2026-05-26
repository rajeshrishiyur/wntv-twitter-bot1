"""System 1 strategy — baseline + 2B + bull flag signal engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from src.data.price_store import PriceStore
from src.markets.baseline import BaselineTracker
from src.strategy.patterns import (
    detect_bull_flag,
    detect_channel_breakout,
    detect_double_bottom,
    detect_double_top,
    detect_momentum,
    detect_wedge_breakout,
)
from src.strategy.signals import Signal, SignalType
from src.strategy.skip_filters import (
    SkipFilterConfig,
    SkipState,
    check_entry_skip,
    note_bull_flag,
    should_emit_skip_watch,
    update_skip_state,
)


class MarketState(str, Enum):
    WATCHING = "WATCHING"
    BASELINE_SET = "BASELINE_SET"
    PATTERN_FORMING = "PATTERN_FORMING"
    BREAKOUT = "BREAKOUT"
    IN_POSITION = "IN_POSITION"


@dataclass
class SideState:
    ticker: str
    side: str
    state: MarketState = MarketState.WATCHING
    entry_price: Optional[float] = None
    last_pattern: Optional[str] = None
    pending_2b_below_baseline: bool = False
    skip_state: SkipState = field(default_factory=SkipState)
    # Trailing-exit tracking (reset after each exit)
    peak_price: Optional[float] = None    # high-water mark since entry (yes side)
    trough_price: Optional[float] = None  # low-water mark since entry (no side)
    # Scale-out flag — once a partial profit-take has fired, the remaining
    # runner uses the wider runner_ceiling instead of the standard ceiling.
    scale_out_fired: bool = False


@dataclass
class System1Engine:
    """State machine per market side implementing System 1 logic.

    Exit logic (combined, in priority order):
      1. Hard -8% stop (final safety net)
      2. Hard ceiling: YES >= max_yes_exit_price (90¢) / NO <= min_no_exit_price
      3. Reverse pattern: 2T fires while long YES, 2B fires while short NO
      4. Trailing std-dev stop: peak - 1σ, with breakeven & lock-in floors
    """

    baseline_tracker: BaselineTracker
    pattern_params: dict = field(default_factory=dict)
    std_dev_window: int = 20
    std_dev_exit_multiplier: float = 1.0  # σ below peak (trailing)
    min_price_ticks: int = 10
    stop_loss_pct: float = 0.08
    skip_config: SkipFilterConfig = field(default_factory=SkipFilterConfig)
    # Trailing-exit knobs
    breakeven_after_gain: float = 0.05    # once unrealized >= 5¢, floor stop at entry
    lock_in_after_gain: float = 0.10      # once >= 10¢, floor stop at entry + lock_in_amount
    lock_in_amount: float = 0.05          # how much profit to guarantee once locked
    max_yes_exit_price: float = 0.90      # hard ceiling on dominant favorites
    min_no_exit_price: float = 0.10       # mirror floor for NO side
    reverse_pattern_exit_enabled: bool = True
    # Fibonacci retracement exit — locks in profit at a structural level once
    # the trade has run meaningfully. Acts as a tighter floor on the trailing
    # stop when the swing is large enough to be statistically significant.
    fib_exit_enabled: bool = True
    fib_retrace_level: float = 0.5        # 0.236, 0.382, 0.5, 0.618, 0.786 are classic
    min_swing_for_fib: float = 0.05       # don't apply fib until +5¢ swing
    # Scale-out — take partial profit at +1σ, let the runner ride to ceiling.
    # Trigger fires only on positions where qty * scale_out_fraction >= 1
    # (i.e. you have enough contracts to actually sell some).
    scale_out_enabled: bool = True
    scale_out_trigger_sigmas: float = 1.0
    scale_out_fraction: float = 0.70      # sell 70% at trigger, ride 30%
    runner_ceiling: float = 0.99          # raised ceiling after scale-out (vs 0.90 default)
    runner_floor: float = 0.01            # mirror for NO side
    # Runner's trail multiplier — after scale-out, tighten the trail because
    # the bulk profit is already locked. 0.5σ below peak preserves more of
    # the move than the standard 1.0σ.
    runner_std_dev_multiplier: float = 0.5
    # Skip pattern detection on stale/garbage markets. A market pinned at
    # 1-3¢ for hours can't form a tradeable breakout — no point logging
    # "2B forming" every poll cycle for these. The dead-side leg of a
    # lopsided match is the most common offender.
    min_signal_price: float = 0.05
    max_signal_price: float = 0.95
    _side_states: dict[str, SideState] = field(default_factory=dict)

    def _state_key(self, ticker: str, side: str) -> str:
        return f"{ticker}:{side}"

    def _get_side_state(self, ticker: str, side: str) -> SideState:
        key = self._state_key(ticker, side)
        if key not in self._side_states:
            self._side_states[key] = SideState(ticker=ticker, side=side)
        return self._side_states[key]

    def reject_entry(self, ticker: str, side: str) -> None:
        """Roll the side state back from IN_POSITION when the broker rejects an entry.

        Called by the engine after broker.handle_signal() returns None for an
        ENTER_LONG signal (e.g. cooldown active, learning gate blocked, risk
        manager rejected, max position reached).

        Without this, the strategy's state machine remains in IN_POSITION based
        on the emitted signal alone, even though no real position exists. That
        causes spurious SCALE_OUT and EXIT signals to fire later (no-ops on the
        broker side, but they pollute the signal log and prevent the strategy
        from seeing fresh entry opportunities until a phantom EXIT triggers).
        """
        key = self._state_key(ticker, side)
        side_state = self._side_states.get(key)
        if side_state is None or side_state.state != MarketState.IN_POSITION:
            return
        side_state.state = MarketState.BASELINE_SET
        side_state.entry_price = None
        side_state.peak_price = None
        side_state.trough_price = None
        side_state.scale_out_fired = False

    def _entry_or_skip(
        self,
        side_state: SideState,
        ticker: str,
        side: str,
        current: float,
        pattern_type: str,
        reason: str,
        metadata: dict,
    ) -> Optional[Signal]:
        """Apply dick-rule skip filters before emitting an entry signal."""
        skip = check_entry_skip(
            side_state.skip_state, current, pattern_type, self.skip_config
        )
        if skip.skip:
            if should_emit_skip_watch(side_state.skip_state, skip.reason):
                return Signal(
                    signal_type=SignalType.WATCH,
                    ticker=ticker,
                    side=side,
                    price=current,
                    reason=skip.reason,
                    pattern_type=pattern_type,
                    metadata={**metadata, "skipped_entry": True},
                )
            return None

        side_state.state = MarketState.IN_POSITION
        side_state.entry_price = current
        side_state.last_pattern = pattern_type
        side_state.peak_price = current
        side_state.trough_price = current
        meta = dict(metadata)
        if skip.size_multiplier < 1.0:
            meta["size_multiplier"] = skip.size_multiplier
        return Signal(
            signal_type=SignalType.ENTER_LONG,
            ticker=ticker,
            side=side,
            price=current,
            reason=reason,
            pattern_type=pattern_type,
            metadata=meta,
        )

    def _make_exit_signal(
        self,
        side_state: SideState,
        ticker: str,
        side: str,
        current: float,
        reason: str,
        metadata: dict,
    ) -> Signal:
        return Signal(
            signal_type=SignalType.EXIT,
            ticker=ticker,
            side=side,
            price=current,
            reason=reason,
            pattern_type=side_state.last_pattern or "exit",
            metadata=metadata,
        )

    def _evaluate_exit(
        self,
        side_state: SideState,
        ticker: str,
        side: str,
        current: float,
        price_store: PriceStore,
        prices: list[float],
        timestamps: list[float],
    ) -> Optional[Signal]:
        """Combined exit evaluator: hard-stop > ceiling > reverse pattern > trailing.

        Priority order matters: the hardest safety nets fire first.
        """
        entry = side_state.entry_price
        if entry is None:
            return None

        # Maintain high/low watermarks since entry
        if side == "yes":
            side_state.peak_price = max(side_state.peak_price or entry, current)
        else:
            side_state.trough_price = min(side_state.trough_price or entry, current)

        # 1. Hard stop-loss (final safety net) — unchanged from original logic
        if side == "yes":
            hard_stop = entry * (1 - self.stop_loss_pct)
            if current <= hard_stop:
                return self._make_exit_signal(
                    side_state, ticker, side, current,
                    f"Hard stop-loss ({self.stop_loss_pct:.0%} from entry)",
                    {"entry": entry, "stop": hard_stop},
                )
        else:
            hard_stop = entry * (1 + self.stop_loss_pct)
            if current >= hard_stop:
                return self._make_exit_signal(
                    side_state, ticker, side, current,
                    f"Hard stop-loss ({self.stop_loss_pct:.0%} from entry)",
                    {"entry": entry, "stop": hard_stop},
                )

        # 2. Hard ceiling/floor — lock in profits on dominant favorites.
        # Once scale-out has fired, the runner gets the wider runner_ceiling.
        active_ceiling = self.runner_ceiling if side_state.scale_out_fired else self.max_yes_exit_price
        active_floor = self.runner_floor if side_state.scale_out_fired else self.min_no_exit_price
        if side == "yes" and current >= active_ceiling:
            return self._make_exit_signal(
                side_state, ticker, side, current,
                (
                    f"{'Runner ceiling' if side_state.scale_out_fired else 'Hard ceiling'} "
                    f"reached ({active_ceiling:.0%}) — thin upside remaining"
                ),
                {"entry": entry, "ceiling": active_ceiling,
                 "locked_gain": current - entry,
                 "runner": side_state.scale_out_fired},
            )
        if side == "no" and current <= active_floor:
            return self._make_exit_signal(
                side_state, ticker, side, current,
                (
                    f"{'Runner floor' if side_state.scale_out_fired else 'Hard floor'} "
                    f"reached ({active_floor:.0%}) — thin downside remaining"
                ),
                {"entry": entry, "floor": active_floor,
                 "locked_gain": entry - current,
                 "runner": side_state.scale_out_fired},
            )

        # 3. Reverse pattern exit — bearish for long YES, bullish for short NO
        if self.reverse_pattern_exit_enabled:
            db_params = self.pattern_params.get("double_bottom", {})
            if side == "yes":
                double_top = detect_double_top(prices, timestamps, db_params)
                if double_top and double_top.confirmed:
                    return self._make_exit_signal(
                        side_state, ticker, side, current,
                        "Reverse pattern: 2T confirmed (bearish reversal)",
                        {"entry": entry, "neckline": double_top.neckline,
                         "peak": side_state.peak_price},
                    )
            else:
                double_bottom = detect_double_bottom(prices, timestamps, db_params)
                if double_bottom and double_bottom.confirmed:
                    return self._make_exit_signal(
                        side_state, ticker, side, current,
                        "Reverse pattern: 2B confirmed (bullish reversal)",
                        {"entry": entry, "neckline": double_bottom.neckline,
                         "trough": side_state.trough_price},
                    )

        std = price_store.rolling_std(ticker, self.std_dev_window)

        # 4. Scale-out — take partial profit at +N σ above entry (yes side)
        # or -N σ below entry (no side). Fires only once per position.
        if (
            self.scale_out_enabled
            and not side_state.scale_out_fired
            and std > 0
            and self.scale_out_fraction > 0
        ):
            scale_threshold = std * self.scale_out_trigger_sigmas
            if side == "yes" and current >= entry + scale_threshold:
                return Signal(
                    signal_type=SignalType.SCALE_OUT,
                    ticker=ticker,
                    side=side,
                    price=current,
                    reason=(
                        f"Scale-out: +{self.scale_out_trigger_sigmas:.1f}σ above entry "
                        f"— taking {self.scale_out_fraction:.0%} profit, "
                        f"runner targets {self.runner_ceiling:.0%}"
                    ),
                    pattern_type=side_state.last_pattern or "scale_out",
                    metadata={
                        "entry": entry,
                        "fraction": self.scale_out_fraction,
                        "trigger_price": entry + scale_threshold,
                        "runner_ceiling": self.runner_ceiling,
                    },
                )
            if side == "no" and current <= entry - scale_threshold:
                return Signal(
                    signal_type=SignalType.SCALE_OUT,
                    ticker=ticker,
                    side=side,
                    price=current,
                    reason=(
                        f"Scale-out: -{self.scale_out_trigger_sigmas:.1f}σ below entry "
                        f"— taking {self.scale_out_fraction:.0%} profit, "
                        f"runner targets {self.runner_floor:.0%}"
                    ),
                    pattern_type=side_state.last_pattern or "scale_out",
                    metadata={
                        "entry": entry,
                        "fraction": self.scale_out_fraction,
                        "trigger_price": entry - scale_threshold,
                        "runner_floor": self.runner_floor,
                    },
                )

        # 5. Trailing std-dev stop with breakeven & lock-in floors.
        # After scale-out, tighten the trail because the bulk profit is
        # already locked — runner gives back less from the peak.
        active_multiplier = (
            self.runner_std_dev_multiplier
            if side_state.scale_out_fired
            else self.std_dev_exit_multiplier
        )
        threshold = std * active_multiplier
        if threshold <= 0:
            return None

        if side == "yes":
            peak = side_state.peak_price or entry
            unrealized = peak - entry
            trail_stop = peak - threshold
            floor_label = (
                f"runner trail ({active_multiplier:.1f}σ)"
                if side_state.scale_out_fired
                else "trailing"
            )
            if unrealized >= self.lock_in_after_gain:
                lock_floor = entry + self.lock_in_amount
                if lock_floor > trail_stop:
                    trail_stop = lock_floor
                    floor_label = f"lock-in (+{self.lock_in_amount:.2f})"
            elif unrealized >= self.breakeven_after_gain:
                if entry > trail_stop:
                    trail_stop = entry
                    floor_label = "breakeven"
            # Fibonacci retracement floor — locks in N% of the swing as a
            # structural exit level. Often coincides with where other traders
            # take profit, so it's a high-probability turning point.
            if self.fib_exit_enabled and unrealized >= self.min_swing_for_fib:
                fib_floor = peak - self.fib_retrace_level * unrealized
                if fib_floor > trail_stop:
                    trail_stop = fib_floor
                    floor_label = f"fib {self.fib_retrace_level:.0%} retrace"
            if current <= trail_stop:
                return self._make_exit_signal(
                    side_state, ticker, side, current,
                    f"Trailing stop ({floor_label}): exit @ {trail_stop:.4f} from peak {peak:.4f}",
                    {"entry": entry, "peak": peak, "stop": trail_stop,
                     "std": std, "floor": floor_label,
                     "swing": unrealized},
                )
        else:
            trough = side_state.trough_price or entry
            unrealized = entry - trough
            trail_stop = trough + threshold
            floor_label = (
                f"runner trail ({active_multiplier:.1f}σ)"
                if side_state.scale_out_fired
                else "trailing"
            )
            if unrealized >= self.lock_in_after_gain:
                lock_floor = entry - self.lock_in_amount
                if lock_floor < trail_stop:
                    trail_stop = lock_floor
                    floor_label = f"lock-in (-{self.lock_in_amount:.2f})"
            elif unrealized >= self.breakeven_after_gain:
                if entry < trail_stop:
                    trail_stop = entry
                    floor_label = "breakeven"
            # Fib retracement mirror for NO side
            if self.fib_exit_enabled and unrealized >= self.min_swing_for_fib:
                fib_floor = trough + self.fib_retrace_level * unrealized
                if fib_floor < trail_stop:
                    trail_stop = fib_floor
                    floor_label = f"fib {self.fib_retrace_level:.0%} retrace"
            if current >= trail_stop:
                return self._make_exit_signal(
                    side_state, ticker, side, current,
                    f"Trailing stop ({floor_label}): exit @ {trail_stop:.4f} from trough {trough:.4f}",
                    {"entry": entry, "trough": trough, "stop": trail_stop,
                     "std": std, "floor": floor_label,
                     "swing": unrealized},
                )

        return None

    def evaluate(
        self,
        ticker: str,
        side: str,
        price_store: PriceStore,
        market_title: str = "",
    ) -> list[Signal]:
        signals: list[Signal] = []
        prices = price_store.get_prices(ticker)
        timestamps = price_store.get_timestamps(ticker)

        # Always capture baseline from first observed price
        if prices:
            self.baseline_tracker.ensure_from_price(ticker, side, prices[0], market_title)

        if len(prices) < self.min_price_ticks:
            return signals

        current = prices[-1]
        baseline = self.baseline_tracker.get(ticker, side)
        if baseline is None:
            return signals
        side_state = self._get_side_state(ticker, side)
        update_skip_state(side_state.skip_state, prices, current, self.skip_config)

        if side_state.state == MarketState.WATCHING:
            side_state.state = MarketState.BASELINE_SET

        if side_state.state == MarketState.IN_POSITION and side_state.entry_price is not None:
            exit_signal = self._evaluate_exit(
                side_state, ticker, side, current, price_store, prices, timestamps
            )
            if exit_signal is not None:
                signals.append(exit_signal)
                if exit_signal.signal_type == SignalType.SCALE_OUT:
                    # Position stays open with smaller qty; runner trails on
                    # subsequent ticks under the wider runner_ceiling.
                    side_state.scale_out_fired = True
                else:
                    side_state.state = MarketState.BASELINE_SET
                    side_state.entry_price = None
                    side_state.peak_price = None
                    side_state.trough_price = None
                    side_state.scale_out_fired = False
                return signals

        # Skip pattern detection on stale extreme-priced markets. If the
        # market is pinned at <5¢ or >95¢, there's no tradeable setup —
        # baseline is already captured, in-position handling already ran,
        # so we can safely bail and stop logging WATCH spam.
        if current < self.min_signal_price or current > self.max_signal_price:
            return signals

        above_baseline = current > baseline.baseline_price
        below_baseline = current < baseline.baseline_price

        db_params = self.pattern_params.get("double_bottom", {})
        bf_params = self.pattern_params.get("bull_flag", {})
        ch_params = self.pattern_params.get("channel", {})
        wedge_params = self.pattern_params.get("wedge", {})
        mom_params = self.pattern_params.get("momentum", {})

        # User's chart pattern: 2B forms below baseline (yellow line), then price
        # crosses back above baseline after neckline break → enter (green circle).
        if (
            side_state.pending_2b_below_baseline
            and above_baseline
            and side_state.state != MarketState.IN_POSITION
        ):
            entry = self._entry_or_skip(
                side_state,
                ticker,
                side,
                current,
                "double_bottom_baseline_cross",
                "2B below baseline — price crossed back above baseline",
                {"baseline": baseline.baseline_price},
            )
            if entry:
                side_state.pending_2b_below_baseline = False
                signals.append(entry)
            return signals

        # Skip entry detection if we're already managing a position — the
        # broker would block the duplicate trade anyway, and firing entry
        # signals while in-position resets peak_price/trough_price (because
        # _entry_or_skip re-seeds them), which destroys trailing-stop history.
        if side_state.state == MarketState.IN_POSITION:
            return signals

        # Above baseline: priority channel/wedge > 2B > bull flag > momentum
        if above_baseline:
            channel = detect_channel_breakout(prices, timestamps, ch_params)
            wedge = detect_wedge_breakout(prices, timestamps, wedge_params)
            double_bottom = detect_double_bottom(prices, timestamps, db_params)
            bull_flag = detect_bull_flag(prices, timestamps, bf_params)
            momentum = detect_momentum(prices, timestamps, mom_params)

            if bull_flag:
                note_bull_flag(
                    side_state.skip_state,
                    forming=True,
                    confirmed=bool(bull_flag.confirmed),
                )

            entry: Optional[Signal] = None
            if channel and channel.confirmed:
                entry = self._entry_or_skip(
                    side_state,
                    ticker,
                    side,
                    current,
                    "channel_breakout",
                    "Channel breakout above upper bound",
                    {
                        "baseline": baseline.baseline_price,
                        "channel_high": channel.channel_high,
                        "breakout_level": channel.breakout_level,
                    },
                )
            elif wedge and wedge.confirmed:
                entry = self._entry_or_skip(
                    side_state,
                    ticker,
                    side,
                    current,
                    "wedge_breakout",
                    "Wedge breakout above upper bound",
                    {
                        "baseline": baseline.baseline_price,
                        "breakout_level": wedge.breakout_level,
                    },
                )
            elif double_bottom and double_bottom.confirmed:
                entry = self._entry_or_skip(
                    side_state,
                    ticker,
                    side,
                    current,
                    "double_bottom",
                    "2B breakout above baseline",
                    {
                        "baseline": baseline.baseline_price,
                        "neckline": double_bottom.neckline,
                    },
                )
            elif bull_flag and bull_flag.confirmed:
                entry = self._entry_or_skip(
                    side_state,
                    ticker,
                    side,
                    current,
                    "bull_flag",
                    "Bull flag breakout above baseline",
                    {"baseline": baseline.baseline_price},
                )
            elif momentum and momentum.confirmed:
                entry = self._entry_or_skip(
                    side_state,
                    ticker,
                    side,
                    current,
                    "momentum",
                    "Strong upward momentum (rocketing trend)",
                    {
                        "baseline": baseline.baseline_price,
                        "slope_pct": momentum.slope_pct,
                    },
                )

            if entry:
                signals.append(entry)
            elif channel or wedge or double_bottom or bull_flag or momentum:
                side_state.state = MarketState.PATTERN_FORMING

        # Below baseline: form 2B, then wait for price to cross back above baseline
        elif below_baseline:
            double_bottom = detect_double_bottom(prices, timestamps, db_params)
            if double_bottom and double_bottom.confirmed:
                side_state.pending_2b_below_baseline = True
                side_state.state = MarketState.PATTERN_FORMING
                side_state.last_pattern = "2B_below_baseline"
                signals.append(
                    Signal(
                        signal_type=SignalType.WATCH,
                        ticker=ticker,
                        side=side,
                        price=current,
                        reason="2B confirmed below baseline — watching for cross above baseline",
                        pattern_type="double_bottom",
                        metadata={
                            "baseline": baseline.baseline_price,
                            "neckline": double_bottom.neckline,
                        },
                    )
                )
            elif double_bottom:
                side_state.state = MarketState.PATTERN_FORMING
                signals.append(
                    Signal(
                        signal_type=SignalType.WATCH,
                        ticker=ticker,
                        side=side,
                        price=current,
                        reason="2B forming below baseline",
                        pattern_type="double_bottom",
                        metadata={"baseline": baseline.baseline_price},
                    )
                )

            # Bearish mirror: double top below baseline → short / buy NO
            double_top = detect_double_top(prices, timestamps, db_params)
            if double_top and double_top.confirmed and current < baseline.baseline_price:
                short_side = "no" if side == "yes" else "yes"
                skip = check_entry_skip(
                    side_state.skip_state, current, "double_top", self.skip_config
                )
                if skip.skip:
                    if should_emit_skip_watch(side_state.skip_state, skip.reason):
                        signals.append(
                            Signal(
                                signal_type=SignalType.WATCH,
                                ticker=ticker,
                                side=short_side,
                                price=current,
                                reason=skip.reason,
                                pattern_type="double_top",
                                metadata={"baseline": baseline.baseline_price, "skipped_entry": True},
                            )
                        )
                else:
                    signals.append(
                        Signal(
                            signal_type=SignalType.ENTER_SHORT,
                            ticker=ticker,
                            side=short_side,
                            price=current,
                            reason="Double top breakdown below baseline",
                            pattern_type="double_top",
                            metadata={"baseline": baseline.baseline_price},
                        )
                    )

        return signals
