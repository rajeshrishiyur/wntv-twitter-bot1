"""Technical pattern detection on price time series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


def _linear_slope(values: list[float]) -> float:
    """Least-squares slope over index positions."""
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den if den else 0.0


@dataclass
class DoubleBottomPattern:
    first_low_idx: int
    second_low_idx: int
    neckline_idx: int
    first_low: float
    second_low: float
    neckline: float
    breakout_level: float
    confirmed: bool = False


@dataclass
class ChannelPattern:
    start_idx: int
    end_idx: int
    upper_slope: float
    lower_slope: float
    channel_high: float
    channel_low: float
    breakout_level: float
    confirmed: bool = False


@dataclass
class WedgePattern:
    start_idx: int
    end_idx: int
    upper_slope: float
    lower_slope: float
    apex_idx: int
    breakout_level: float
    confirmed: bool = False


@dataclass
class MomentumPattern:
    lookback_ticks: int
    slope: float
    slope_pct: float
    relative_strength: float
    confirmed: bool = False


@dataclass
class BullFlagPattern:
    flagpole_start_idx: int
    flagpole_end_idx: int
    consolidation_start_idx: int
    consolidation_end_idx: int
    flagpole_high: float
    flagpole_low: float
    channel_high: float
    channel_low: float
    confirmed: bool = False


def _local_minima(prices: list[float], window: int = 2) -> list[int]:
    indices: list[int] = []
    for i in range(window, len(prices) - window):
        segment = prices[i - window : i + window + 1]
        if prices[i] == min(segment):
            indices.append(i)
    return indices


def _local_maxima(prices: list[float], window: int = 2) -> list[int]:
    indices: list[int] = []
    for i in range(window, len(prices) - window):
        segment = prices[i - window : i + window + 1]
        if prices[i] == max(segment):
            indices.append(i)
    return indices


def detect_double_bottom(
    prices: list[float],
    timestamps: list[float],
    params: dict,
) -> Optional[DoubleBottomPattern]:
    """
    Detect a 2B (double bottom) pattern.

    Heuristic: two distinct lows separated by a bounce (neckline peak),
    with similar depth and within a max time window.
    """
    lookback = params.get("lookback_ticks", 60)
    max_bottom_deviation_pct = params.get(
        "min_depth_pct", params.get("max_bottom_deviation_pct", 0.05)
    )
    min_bounce_pct = params.get("min_bounce_pct", 0.015)
    min_ticks_between = params.get("min_ticks_between_bottoms", 3)
    max_time = params.get("max_time_between_bottoms_seconds", 1800)
    breakout_pct = params.get("breakout_confirm_pct", 0.005)

    if len(prices) < 10:
        return None

    series = prices[-lookback:]
    ts_series = timestamps[-lookback:] if timestamps else list(range(len(series)))
    offset = len(prices) - len(series)

    lows = _local_minima(series, window=1)
    if len(lows) < 2:
        return None

    best: Optional[DoubleBottomPattern] = None

    for i in range(len(lows) - 1):
        first_idx = lows[i]
        for second_idx in lows[i + 1 :]:
            if second_idx - first_idx < min_ticks_between:
                continue
            if timestamps and ts_series[second_idx] - ts_series[first_idx] > max_time:
                continue

            first_low = series[first_idx]
            second_low = series[second_idx]
            avg_low = (first_low + second_low) / 2
            if avg_low <= 0:
                continue

            # Bottoms should be at similar levels (within max deviation)
            deviation = abs(first_low - second_low) / avg_low
            if deviation > max_bottom_deviation_pct:
                continue

            mid_slice = series[first_idx:second_idx]
            if not mid_slice:
                continue
            neckline = max(mid_slice)
            bounce = (neckline - avg_low) / avg_low
            if bounce < min_bounce_pct:
                continue

            neckline_idx = first_idx + mid_slice.index(neckline)
            breakout_level = neckline * (1 + breakout_pct)
            confirmed = series[-1] >= breakout_level

            pattern = DoubleBottomPattern(
                first_low_idx=offset + first_idx,
                second_low_idx=offset + second_idx,
                neckline_idx=offset + neckline_idx,
                first_low=first_low,
                second_low=second_low,
                neckline=neckline,
                breakout_level=breakout_level,
                confirmed=confirmed,
            )
            if best is None or second_idx > best.second_low_idx - offset:
                best = pattern

    return best


def detect_bull_flag(
    prices: list[float],
    timestamps: list[float],
    params: dict,
) -> Optional[BullFlagPattern]:
    """
    Detect bull flag: sharp upward flagpole followed by shallow consolidation channel.
    """
    del timestamps  # reserved for time-based constraints
    min_flagpole_pct = params.get("min_flagpole_pct", 0.03)
    max_retrace = params.get("max_retrace_pct", 0.5)
    min_consol = params.get("min_consolidation_ticks", 5)
    max_consol = params.get("max_consolidation_ticks", 30)
    breakout_pct = params.get("breakout_confirm_pct", 0.005)

    if len(prices) < min_consol + 5:
        return None

    # Search for flagpole ending near recent consolidation
    for consol_len in range(min_consol, min(max_consol, len(prices) - 4) + 1):
        # Exclude the latest tick(s) from consolidation body when checking slope
        consol_body = prices[-consol_len:-1] if consol_len > 2 else prices[-consol_len:]
        consol = prices[-consol_len:]
        pre = prices[-consol_len - 5 : -consol_len]
        if len(pre) < 3 or len(consol_body) < 2:
            continue

        flagpole_low = min(pre)
        flagpole_high = max(pre)
        if flagpole_low <= 0:
            continue
        flagpole_rise = (flagpole_high - flagpole_low) / flagpole_low
        if flagpole_rise < min_flagpole_pct:
            continue

        channel_high = max(consol_body)
        channel_low = min(consol_body)
        pole_range = flagpole_high - flagpole_low
        if pole_range <= 0:
            continue
        retrace = (flagpole_high - channel_low) / pole_range
        if retrace > max_retrace:
            continue

        # Consolidation should drift down or sideways (allow mild uptick before breakout)
        slope = consol_body[-1] - consol_body[0]
        if slope > flagpole_high * 0.02:
            continue

        breakout_level = channel_high * (1 + breakout_pct)
        confirmed = prices[-1] >= breakout_level

        return BullFlagPattern(
            flagpole_start_idx=len(prices) - consol_len - len(pre),
            flagpole_end_idx=len(prices) - consol_len - 1,
            consolidation_start_idx=len(prices) - consol_len,
            consolidation_end_idx=len(prices) - 1,
            flagpole_high=flagpole_high,
            flagpole_low=flagpole_low,
            channel_high=channel_high,
            channel_low=channel_low,
            confirmed=confirmed,
        )

    return None


def detect_channel_breakout(
    prices: list[float],
    timestamps: list[float],
    params: dict,
) -> Optional[ChannelPattern]:
    """
    Detect parallel channel and breakout above upper bound.

    Heuristic: sliding window with similar upper/lower slopes; enter on
    close above upper channel (Kazonomics yellow projected line).
    """
    del timestamps
    lookback = params.get("lookback_ticks", 40)
    min_ticks = params.get("min_channel_ticks", 12)
    max_slope_diff = params.get("max_slope_diff", 0.002)
    breakout_pct = params.get("breakout_confirm_pct", 0.005)
    min_width_pct = params.get("min_channel_width_pct", 0.01)

    if len(prices) < min_ticks:
        return None

    series = prices[-lookback:]
    offset = len(prices) - len(series)
    best: Optional[ChannelPattern] = None

    for win_len in range(min_ticks, len(series) + 1):
        start = len(series) - win_len
        end = len(series)
        window = series[start:end]
        if len(window) < min_ticks:
            continue

        highs_idx = _local_maxima(window, window=1)
        lows_idx = _local_minima(window, window=1)
        if len(highs_idx) < 2 or len(lows_idx) < 2:
            continue

        high_vals = [window[i] for i in highs_idx]
        low_vals = [window[i] for i in lows_idx]
        upper_slope = _linear_slope(high_vals)
        lower_slope = _linear_slope(low_vals)
        if abs(upper_slope - lower_slope) > max_slope_diff:
            continue

        # Channel levels at prior ticks (exclude latest for breakout check)
        body = window[:-1] if len(window) > 3 else window
        tail = body[-min(5, len(body)):]
        channel_high = max(tail)
        channel_low = min(tail)
        mid = (channel_high + channel_low) / 2
        if mid <= 0:
            continue
        width_pct = (channel_high - channel_low) / mid
        if width_pct < min_width_pct:
            continue

        breakout_level = channel_high * (1 + breakout_pct)
        confirmed = series[-1] >= breakout_level

        pattern = ChannelPattern(
            start_idx=offset + start,
            end_idx=offset + end - 1,
            upper_slope=upper_slope,
            lower_slope=lower_slope,
            channel_high=channel_high,
            channel_low=channel_low,
            breakout_level=breakout_level,
            confirmed=confirmed,
        )
        if best is None or win_len >= best.end_idx - best.start_idx:
            best = pattern

    return best


def detect_wedge_breakout(
    prices: list[float],
    timestamps: list[float],
    params: dict,
) -> Optional[WedgePattern]:
    """Rising/falling wedge with converging trendlines; breakout above upper wedge."""
    del timestamps
    lookback = params.get("lookback_ticks", 40)
    min_ticks = params.get("min_wedge_ticks", 10)
    breakout_pct = params.get("breakout_confirm_pct", 0.005)
    min_convergence = params.get("min_convergence", 0.0005)

    if len(prices) < min_ticks:
        return None

    series = prices[-lookback:]
    offset = len(prices) - len(series)

    for win_len in range(min_ticks, len(series) + 1):
        window = series[-win_len:]
        highs_idx = _local_maxima(window, window=1)
        lows_idx = _local_minima(window, window=1)
        if len(highs_idx) < 2 or len(lows_idx) < 2:
            continue

        high_vals = [window[i] for i in highs_idx]
        low_vals = [window[i] for i in lows_idx]
        upper_slope = _linear_slope(high_vals)
        lower_slope = _linear_slope(low_vals)

        # Converging: upper falling or flat, lower rising (bullish wedge breakout up)
        if upper_slope > -min_convergence or lower_slope < min_convergence:
            continue
        if upper_slope >= lower_slope:
            continue

        channel_high = max(window[-3:])
        breakout_level = channel_high * (1 + breakout_pct)
        confirmed = series[-1] >= breakout_level
        apex_idx = offset + len(series) - 1

        return WedgePattern(
            start_idx=offset + len(series) - win_len,
            end_idx=offset + len(series) - 1,
            upper_slope=upper_slope,
            lower_slope=lower_slope,
            apex_idx=apex_idx,
            breakout_level=breakout_level,
            confirmed=confirmed,
        )

    return None


def detect_momentum(
    prices: list[float],
    timestamps: list[float],
    params: dict,
) -> Optional[MomentumPattern]:
    """
    Strong upward trend slope — team 'quietly rocketing' into the game.
    """
    del timestamps
    lookback = params.get("lookback_ticks", 30)
    min_slope_pct = params.get("min_slope_pct", 0.001)
    min_ticks = params.get("min_ticks", 15)

    if len(prices) < min_ticks:
        return None

    window = prices[-lookback:]
    slope = _linear_slope(window)
    base = window[0] if window[0] > 0 else 1.0
    slope_pct = slope / base
    confirmed = slope_pct >= min_slope_pct and window[-1] > window[0]

    if not confirmed:
        return None

    return MomentumPattern(
        lookback_ticks=len(window),
        slope=slope,
        slope_pct=slope_pct,
        relative_strength=slope_pct,
        confirmed=True,
    )


def compare_momentum_slopes(
    prices_a: list[float],
    prices_b: list[float],
    params: dict,
) -> Optional[str]:
    """
    Compare trend slopes between two sides/markets.
    Returns 'a', 'b', or None if neither shows meaningful momentum.
    """
    min_slope_pct = params.get("min_slope_pct", 0.001)
    lookback = params.get("lookback_ticks", 30)

    if len(prices_a) < 5 or len(prices_b) < 5:
        return None

    slope_a = _linear_slope(prices_a[-lookback:]) / max(prices_a[-lookback:][0], 0.01)
    slope_b = _linear_slope(prices_b[-lookback:]) / max(prices_b[-lookback:][0], 0.01)

    if slope_a >= min_slope_pct and slope_a > slope_b * 1.2:
        return "a"
    if slope_b >= min_slope_pct and slope_b > slope_a * 1.2:
        return "b"
    return None


def detect_double_top(
    prices: list[float],
    timestamps: list[float],
    params: dict,
) -> Optional[DoubleBottomPattern]:
    """Mirror of double bottom for bearish reversal (two peaks)."""
    inverted = [-p for p in prices]
    result = detect_double_bottom(inverted, timestamps, params)
    if result is None:
        return None
    return DoubleBottomPattern(
        first_low_idx=result.first_low_idx,
        second_low_idx=result.second_low_idx,
        neckline_idx=result.neckline_idx,
        first_low=-result.first_low,
        second_low=-result.second_low,
        neckline=-result.neckline,
        breakout_level=-result.breakout_level,
        confirmed=result.confirmed,
    )
