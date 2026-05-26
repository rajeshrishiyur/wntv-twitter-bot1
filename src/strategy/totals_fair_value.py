"""Pace-projection fair-value model for NBA totals markets.

Pure math; no I/O. Given a live :class:`NBAGameState` and a strike (or strike
bucket), compute the model probability that the final combined total lands in
the bucket. The strategy module compares this to the Kalshi quote to size
edges.

Model summary
-------------
Let ``T`` be the final combined total. We model it as Normal:

    T ~ N(expected_finish, sigma**2)

where::

    expected_finish = total_so_far + pace_per_min * minutes_remaining * pace_adj
    sigma           = sigma_per_min * sqrt(max(minutes_remaining, 0.01))

``pace_adj`` is an NBA-specific multiplier on the *remaining* expected scoring
that accounts for game-state effects the raw extrapolation can't see:

* **Garbage time**: blowouts (|score_diff| > threshold) late in Q4 collapse
  scoring as bench mobs run clock — pace_adj < 1.
* **Clutch fouling**: close games (|score_diff| < threshold) in the final
  minutes inflate scoring via intentional fouls + free-throw parade —
  pace_adj > 1.
* **Second-half lift**: NBA H2 scores systematically run a few points above
  H1 (more FT volume, more whistles); pace_adj slightly > 1 between halftime
  and the late-game garbage/clutch window.

These factors are multiplicative on the remaining-time component only, so the
already-scored points are never adjusted.

Bucket interpretation
---------------------
Kalshi NBA totals strikes (e.g. ``KXNBATOTAL-...-216``, ``-219``, ``-222``)
are bucketed. Convention adopted here: each strike defines the inclusive
*lower* bound of its bucket, and the next strike up is the (exclusive) upper
bound. The lowest strike's bucket extends to ``-inf`` ("under N+gap") and the
highest strike's bucket extends to ``+inf`` ("over the ladder").

If the strike ladder is unknown or only one strike is provided, we fall back
to a 3-point bucket centred on the strike — typical Kalshi spacing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

# Avoid a hard dependency on scipy; math.erf gives us the Normal CDF directly.
_SQRT_2 = math.sqrt(2.0)


def _norm_cdf(x: float, mean: float, sd: float) -> float:
    """Cumulative distribution function of N(mean, sd**2). sd > 0."""
    if sd <= 0:
        # Degenerate distribution: mass at the mean.
        return 0.0 if x < mean else 1.0
    return 0.5 * (1.0 + math.erf((x - mean) / (sd * _SQRT_2)))


# ---------------------------------------------------------------------------
# Pace adjustments


@dataclass
class PaceAdjConfig:
    """Tunable factors for NBA-specific pace adjustments."""

    garbage_time_threshold_pts: float = 18.0
    garbage_time_window_seconds: float = 360.0  # last 6 min of regulation
    garbage_time_factor: float = 0.70

    clutch_threshold_pts: float = 8.0
    clutch_window_seconds: float = 180.0  # last 3 min of regulation
    clutch_factor: float = 1.30

    second_half_lift: float = 1.04
    # Don't apply the second-half lift in the final-3-min window where the
    # clutch / garbage-time regimes are already taking over.
    second_half_lift_min_remaining_seconds: float = 180.0


def compute_pace_adj(
    *,
    score_diff: float,
    seconds_remaining_total: float,
    seconds_elapsed_total: float,
    period: int,
    cfg: Optional[PaceAdjConfig] = None,
) -> float:
    """Return the multiplicative pace adjustment for the remaining-time term.

    Priority (most-specific first):
        1. Clutch fouling regime (close + final 3 min of Q4+).
        2. Garbage-time regime (blowout + last 6 min of Q4+).
        3. Second-half lift (post-halftime, but not the last 3 min).
        4. Default 1.0.
    """
    cfg = cfg or PaceAdjConfig()
    in_late_game = period >= 4 and seconds_remaining_total <= cfg.clutch_window_seconds
    in_clutch_blowout_window = (
        period >= 4 and seconds_remaining_total <= cfg.garbage_time_window_seconds
    )

    if (
        in_late_game
        and abs(score_diff) <= cfg.clutch_threshold_pts
    ):
        return cfg.clutch_factor
    if (
        in_clutch_blowout_window
        and abs(score_diff) >= cfg.garbage_time_threshold_pts
    ):
        return cfg.garbage_time_factor
    if (
        seconds_elapsed_total >= 1440.0  # past halftime
        and seconds_remaining_total > cfg.second_half_lift_min_remaining_seconds
    ):
        return cfg.second_half_lift
    return 1.0


# ---------------------------------------------------------------------------
# Expected-finish + sigma


@dataclass
class FairValueResult:
    """One snapshot of the fair-value model for a strike bucket."""

    expected_finish: float
    sigma: float
    pace_adj: float
    fair_p: float
    bucket_low: float
    bucket_high: float


def expected_finish(
    *,
    total_so_far: float,
    pace_per_min: float,
    seconds_remaining_total: float,
    pace_adj: float = 1.0,
) -> float:
    minutes_remaining = max(0.0, seconds_remaining_total / 60.0)
    return float(total_so_far) + float(pace_per_min) * minutes_remaining * float(pace_adj)


def remaining_sigma(
    *,
    seconds_remaining_total: float,
    sigma_per_min: float,
) -> float:
    minutes_remaining = max(0.01, seconds_remaining_total / 60.0)
    return float(sigma_per_min) * math.sqrt(minutes_remaining)


# ---------------------------------------------------------------------------
# Bucket bounds


def bucket_bounds(
    strike: float,
    sibling_strikes: Iterable[float] = (),
    *,
    default_width: float = 3.0,
) -> tuple[float, float]:
    """Resolve the (low, high) range for a Kalshi strike bucket.

    Convention: ``strike`` is the inclusive lower bound; the next-higher
    sibling strike is the exclusive upper bound. The lowest strike extends to
    ``-inf`` and the highest extends to ``+inf``. With no siblings, fall back
    to a width-``default_width`` bucket centred on the strike.
    """
    siblings = sorted({float(s) for s in sibling_strikes if s is not None})
    if not siblings or float(strike) not in siblings:
        # No ladder context: centre a default-width bucket on the strike.
        half = default_width / 2.0
        return float(strike) - half, float(strike) + half

    idx = siblings.index(float(strike))
    if idx == 0:
        low = float("-inf")
    else:
        low = float(strike)
    # Special-case the lowest strike (it represents "the under tail")
    if idx == 0:
        high = siblings[1] if len(siblings) > 1 else float(strike) + default_width
        return low, high
    if idx == len(siblings) - 1:
        return float(strike), float("inf")
    return float(strike), siblings[idx + 1]


# ---------------------------------------------------------------------------
# The fair-value computation


def fair_p_total_in_range(
    *,
    total_so_far: float,
    pace_per_min: float,
    seconds_remaining_total: float,
    seconds_elapsed_total: float,
    score_diff: float,
    period: int,
    strike_low: float,
    strike_high: float,
    sigma_per_min: float = 1.6,
    pace_adj_cfg: Optional[PaceAdjConfig] = None,
) -> FairValueResult:
    """Return the model's probability that the final total lands in [low, high).

    ``pace_adj_cfg`` can override the default NBA garbage / clutch / H2-lift
    parameters. ``sigma_per_min`` is the residual standard deviation of total
    points per minute remaining, calibrated empirically from settled outcomes.
    """
    adj = compute_pace_adj(
        score_diff=score_diff,
        seconds_remaining_total=seconds_remaining_total,
        seconds_elapsed_total=seconds_elapsed_total,
        period=period,
        cfg=pace_adj_cfg,
    )
    mu = expected_finish(
        total_so_far=total_so_far,
        pace_per_min=pace_per_min,
        seconds_remaining_total=seconds_remaining_total,
        pace_adj=adj,
    )
    sigma = remaining_sigma(
        seconds_remaining_total=seconds_remaining_total,
        sigma_per_min=sigma_per_min,
    )
    if seconds_remaining_total <= 0:
        # Game over — total is locked at total_so_far. Probability becomes
        # an indicator on whether total_so_far is in the bucket.
        in_bucket = strike_low <= total_so_far < strike_high
        return FairValueResult(
            expected_finish=float(total_so_far),
            sigma=0.0,
            pace_adj=adj,
            fair_p=1.0 if in_bucket else 0.0,
            bucket_low=float(strike_low),
            bucket_high=float(strike_high),
        )
    p_below_low = _norm_cdf(strike_low, mu, sigma)
    p_below_high = _norm_cdf(strike_high, mu, sigma)
    return FairValueResult(
        expected_finish=mu,
        sigma=sigma,
        pace_adj=adj,
        fair_p=max(0.0, min(1.0, p_below_high - p_below_low)),
        bucket_low=float(strike_low),
        bucket_high=float(strike_high),
    )
