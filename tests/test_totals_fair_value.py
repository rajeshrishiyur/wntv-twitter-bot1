"""Unit tests for src.strategy.totals_fair_value (NBA totals math)."""

from __future__ import annotations

import math

import pytest

from src.strategy.totals_fair_value import (
    PaceAdjConfig,
    bucket_bounds,
    compute_pace_adj,
    expected_finish,
    fair_p_total_in_range,
    remaining_sigma,
)


# ---------------------------------------------------------------------------
# expected_finish + sigma


def test_expected_finish_simple():
    # 105 total, pace 4.375 pts/min, 24 min remaining, no adjustment
    ef = expected_finish(
        total_so_far=105, pace_per_min=4.375,
        seconds_remaining_total=1440, pace_adj=1.0,
    )
    assert ef == pytest.approx(105 + 4.375 * 24)


def test_expected_finish_with_pace_adj():
    ef = expected_finish(
        total_so_far=105, pace_per_min=4.375,
        seconds_remaining_total=1440, pace_adj=1.1,
    )
    assert ef == pytest.approx(105 + 4.375 * 24 * 1.1)


def test_remaining_sigma_grows_with_time():
    s_short = remaining_sigma(seconds_remaining_total=60, sigma_per_min=1.6)
    s_long = remaining_sigma(seconds_remaining_total=1440, sigma_per_min=1.6)
    assert s_long > s_short
    assert s_long == pytest.approx(1.6 * math.sqrt(24))


def test_remaining_sigma_clamps_at_minimum():
    """Even at zero remaining, sigma is bounded > 0 so CDF is well-defined."""
    s = remaining_sigma(seconds_remaining_total=0, sigma_per_min=1.6)
    assert s > 0


# ---------------------------------------------------------------------------
# bucket_bounds


def test_bucket_bounds_middle_of_ladder():
    low, high = bucket_bounds(219, [213, 216, 219, 222, 225])
    assert low == 219.0
    assert high == 222.0


def test_bucket_bounds_top_of_ladder():
    low, high = bucket_bounds(225, [213, 216, 219, 222, 225])
    assert low == 225.0
    assert high == float("inf")


def test_bucket_bounds_bottom_of_ladder():
    low, high = bucket_bounds(213, [213, 216, 219, 222, 225])
    assert low == float("-inf")
    assert high == 216.0


def test_bucket_bounds_no_siblings():
    """Single strike in isolation -> centered default-width bucket."""
    low, high = bucket_bounds(220, [], default_width=3.0)
    assert low == pytest.approx(218.5)
    assert high == pytest.approx(221.5)


def test_bucket_bounds_strike_not_in_siblings_falls_back():
    low, high = bucket_bounds(220, [213, 216], default_width=3.0)
    # Strike not in ladder -> default-width centered bucket
    assert low == pytest.approx(218.5)
    assert high == pytest.approx(221.5)


# ---------------------------------------------------------------------------
# pace adjustments


def test_pace_adj_garbage_time():
    adj = compute_pace_adj(
        score_diff=22, seconds_remaining_total=300,
        seconds_elapsed_total=2580, period=4,
    )
    assert adj == 0.70


def test_pace_adj_clutch():
    adj = compute_pace_adj(
        score_diff=4, seconds_remaining_total=120,
        seconds_elapsed_total=2760, period=4,
    )
    assert adj == 1.30


def test_pace_adj_clutch_beats_garbage_time():
    """Even at 18-pt diff, if we're inside the clutch window AND <8pts, clutch wins.

    But this is only triggered when |diff| <= clutch threshold.
    """
    # Boundary: 8pts exactly is clutch.
    adj = compute_pace_adj(
        score_diff=8, seconds_remaining_total=120,
        seconds_elapsed_total=2760, period=4,
    )
    assert adj == 1.30


def test_pace_adj_second_half_lift():
    adj = compute_pace_adj(
        score_diff=5, seconds_remaining_total=720,
        seconds_elapsed_total=2160, period=3,
    )
    assert adj == 1.04


def test_pace_adj_q1_default():
    adj = compute_pace_adj(
        score_diff=2, seconds_remaining_total=2400,
        seconds_elapsed_total=480, period=1,
    )
    assert adj == 1.0


def test_pace_adj_no_lift_in_final_3_min():
    """Late game shouldn't get the H2 lift; it'd double-count with garbage/clutch."""
    # 12 pt diff is between thresholds -> neither garbage (>=18) nor clutch (<=8)
    # -> default 1.0 in the final 3-min window.
    adj = compute_pace_adj(
        score_diff=12, seconds_remaining_total=120,
        seconds_elapsed_total=2760, period=4,
    )
    assert adj == 1.0


# ---------------------------------------------------------------------------
# fair_p_total_in_range — bucket-sum sanity check


def test_bucket_probabilities_sum_to_one():
    """Across a full strike ladder, P(bucket) must sum to ~1.0."""
    strikes = [200, 205, 210, 215, 220, 225, 230, 235, 240]
    total_p = 0.0
    for s in strikes:
        low, high = bucket_bounds(s, strikes)
        fv = fair_p_total_in_range(
            total_so_far=105, pace_per_min=4.4, seconds_remaining_total=1440,
            seconds_elapsed_total=1440, score_diff=5, period=2,
            strike_low=low, strike_high=high, sigma_per_min=1.6,
        )
        total_p += fv.fair_p
    assert total_p == pytest.approx(1.0, abs=1e-6)


def test_bucket_centred_on_expected_finish_is_highest_p():
    """The bucket containing E[total] should have the highest probability."""
    # With 105 total, pace 4.4, 24 min, lift 1.04 -> E[total] = 105 + 4.4*24*1.04 = 214.8
    strikes = [205, 208, 211, 214, 217, 220, 223]
    probs = []
    for s in strikes:
        low, high = bucket_bounds(s, strikes)
        fv = fair_p_total_in_range(
            total_so_far=105, pace_per_min=4.4, seconds_remaining_total=1440,
            seconds_elapsed_total=1440, score_diff=5, period=2,
            strike_low=low, strike_high=high, sigma_per_min=1.6,
        )
        probs.append((s, fv.fair_p))
    # Find highest non-tail bucket (exclude lowest and highest which gobble inf)
    middle = probs[1:-1]
    top = max(middle, key=lambda x: x[1])
    # Should be 211 or 214 (the buckets straddling 214.8)
    assert top[0] in (211, 214)


def test_garbage_time_compresses_expected_finish():
    """Garbage-time pace_adj < 1 should pull E[total] lower than naive."""
    fv_default = fair_p_total_in_range(
        total_so_far=200, pace_per_min=4.4, seconds_remaining_total=300,
        seconds_elapsed_total=2580, score_diff=5, period=4,
        strike_low=215, strike_high=220, sigma_per_min=1.6,
    )
    fv_blowout = fair_p_total_in_range(
        total_so_far=200, pace_per_min=4.4, seconds_remaining_total=300,
        seconds_elapsed_total=2580, score_diff=22, period=4,
        strike_low=215, strike_high=220, sigma_per_min=1.6,
    )
    assert fv_blowout.expected_finish < fv_default.expected_finish
    assert fv_blowout.pace_adj == 0.70


def test_game_over_returns_indicator():
    """When seconds_remaining=0, fair_p is 1.0 if total in bucket else 0.0."""
    fv_in = fair_p_total_in_range(
        total_so_far=218, pace_per_min=0.0, seconds_remaining_total=0,
        seconds_elapsed_total=2880, score_diff=5, period=4,
        strike_low=216, strike_high=219, sigma_per_min=1.6,
    )
    assert fv_in.fair_p == 1.0
    fv_out = fair_p_total_in_range(
        total_so_far=210, pace_per_min=0.0, seconds_remaining_total=0,
        seconds_elapsed_total=2880, score_diff=5, period=4,
        strike_low=216, strike_high=219, sigma_per_min=1.6,
    )
    assert fv_out.fair_p == 0.0


def test_custom_pace_adj_cfg_passes_through():
    cfg = PaceAdjConfig(garbage_time_factor=0.5)
    fv = fair_p_total_in_range(
        total_so_far=200, pace_per_min=4.4, seconds_remaining_total=300,
        seconds_elapsed_total=2580, score_diff=22, period=4,
        strike_low=215, strike_high=220, sigma_per_min=1.6,
        pace_adj_cfg=cfg,
    )
    assert fv.pace_adj == 0.5
