import math

from src.math.edge import (
    evaluate_bayesian_edge,
    kelly_fraction_yes,
    kelly_to_size_multiplier,
    prob_mean_pnl_positive,
)


def test_kelly_yes_positive_edge():
    # π=0.6, p=0.5 → f* = 0.1/0.5 = 0.2
    assert math.isclose(kelly_fraction_yes(0.6, 0.5), 0.2, rel_tol=1e-6)


def test_kelly_yes_no_edge():
    assert kelly_fraction_yes(0.4, 0.5) == 0.0


def test_kelly_multiplier_scales_with_edge():
    m = kelly_to_size_multiplier(0.20, reference_fraction=0.08, fractional=0.25)
    # 0.25 * 0.20 / 0.08 = 0.625
    assert math.isclose(m, 0.625, rel_tol=1e-6)


def test_prob_mean_pnl_positive_winners():
    p = prob_mean_pnl_positive([0.05, 0.04, 0.06, 0.03, 0.05] * 4)
    assert p > 0.9


def test_bayesian_blocks_losing_pattern():
    pnls = [-0.06] * 12
    edge = evaluate_bayesian_edge(
        pnls,
        entry_price=0.50,
        min_samples=10,
        min_prob_profitable=0.55,
    )
    assert not edge.allowed
    assert "BAYES SKIP" in edge.reason


def test_bayesian_boosts_winning_pattern():
    pnls = [0.08] * 15
    edge = evaluate_bayesian_edge(
        pnls,
        entry_price=0.45,
        min_samples=10,
        min_prob_profitable=0.55,
        fractional_kelly=0.35,
    )
    assert edge.allowed
    assert edge.size_multiplier > 1.0
    assert edge.kelly_fraction > 0
