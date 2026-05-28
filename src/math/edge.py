"""Bayesian edge and Kelly sizing for binary prediction-market contracts.

YES contract bought at price p ∈ (0, 1):
  - Pays $1 if event resolves YES (profit 1 − p per contract)
  - Loses entry p if NO

Per-contract expected value:  E[P&L] = π − p   where π is true win probability.

Kelly fraction (bankroll bet on this edge), when π > p:
  f* = (π − p) / (1 − p)

We use a Beta–Binomial posterior on π from historical pattern outcomes, blend with
a one-sided test on mean P&L, then apply fractional Kelly for live sizing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass(frozen=True)
class BayesianEdge:
    """Sufficient statistics for a pattern × sport edge estimate."""

    samples: int
    wins: int
    losses: int
    avg_pnl: float
    total_pnl: float
    posterior_pi: float
    prob_profitable: float
    kelly_fraction: float
    size_multiplier: float
    allowed: bool
    reason: str


def beta_posterior_mean(wins: int, losses: int, alpha0: float, beta0: float) -> float:
    return (alpha0 + wins) / (alpha0 + beta0 + wins + losses)


def prob_win_rate_above(
    threshold: float,
    wins: int,
    losses: int,
    alpha0: float,
    beta0: float,
) -> float:
    """P(π > threshold | data) via normal approximation to Beta posterior."""
    a = alpha0 + wins
    b = beta0 + losses
    n = a + b
    if n <= 0:
        return 0.5
    mean = a / n
    var = (a * b) / (n * n * (n + 1))
    if var <= 0:
        return 1.0 if mean > threshold else 0.0
    z = (mean - threshold) / math.sqrt(var)
    return _norm_cdf(z)


def prob_mean_pnl_positive(pnls: Sequence[float], prior_mean: float = 0.0, prior_n: float = 4.0) -> float:
    """P(true mean P&L > 0 | outcomes) with shrinkage toward prior_mean."""
    n = len(pnls)
    if n == 0:
        return 0.5
    sample_mean = sum(pnls) / n
    if n == 1:
        var = abs(pnls[0]) or 0.01
    else:
        var = sum((x - sample_mean) ** 2 for x in pnls) / (n - 1)
    # Shrink sample mean toward prior (James–Stein style, strength prior_n)
    shrink = prior_n / (prior_n + n)
    est_mean = shrink * prior_mean + (1 - shrink) * sample_mean
    se = math.sqrt(var / n + (prior_mean**2) / max(prior_n, 1) * 0.01)
    if se <= 1e-9:
        return 1.0 if est_mean > 0 else 0.0
    z = est_mean / se
    return _norm_cdf(z)


def kelly_fraction_yes(posterior_pi: float, entry_price: float) -> float:
    """Optimal bankroll fraction for YES at entry_price given π̂."""
    if entry_price <= 0 or entry_price >= 1:
        return 0.0
    edge = posterior_pi - entry_price
    if edge <= 0:
        return 0.0
    return edge / (1.0 - entry_price)


def kelly_to_size_multiplier(
    kelly_f: float,
    *,
    reference_fraction: float = 0.08,
    fractional: float = 0.25,
    min_mult: float = 0.5,
    max_mult: float = 2.0,
) -> float:
    """Map fractional Kelly bankroll share to a multiplier vs baseline risk budget."""
    if reference_fraction <= 0:
        return 1.0
    adjusted = fractional * kelly_f
    raw = adjusted / reference_fraction
    return max(min_mult, min(max_mult, raw))


def evaluate_bayesian_edge(
    pnls: Sequence[float],
    entry_price: float,
    *,
    alpha0: float = 2.0,
    beta0: float = 2.0,
    min_samples: int = 10,
    min_prob_profitable: float = 0.55,
    min_kelly: float = 0.01,
    fractional_kelly: float = 0.25,
    reference_risk_fraction: float = 0.08,
    min_mult: float = 0.5,
    max_mult: float = 2.0,
    probe_multiplier: float = 1.0,
    breakeven_pi: Optional[float] = None,
) -> BayesianEdge:
    """Full Bayesian gate + fractional Kelly sizing for one entry."""
    n = len(pnls)
    wins = sum(1 for p in pnls if p > 0)
    losses = n - wins
    total = sum(pnls)
    avg = total / n if n else 0.0

    pi_hat = beta_posterior_mean(wins, losses, alpha0, beta0)
    threshold = breakeven_pi if breakeven_pi is not None else entry_price
    p_pi = prob_win_rate_above(threshold, wins, losses, alpha0, beta0) if entry_price > 0 else 0.5
    p_pnl = prob_mean_pnl_positive(pnls)
    # Conservative: both win-rate and mean-P&L evidence must agree
    prob_prof = min(p_pi, p_pnl) if n >= 3 else 0.5 * p_pi + 0.5 * p_pnl

    kelly = kelly_fraction_yes(pi_hat, entry_price) if entry_price > 0 else 0.0
    mult = kelly_to_size_multiplier(
        kelly,
        reference_fraction=reference_risk_fraction,
        fractional=fractional_kelly,
        min_mult=min_mult,
        max_mult=max_mult,
    )

    if n < min_samples:
        mult = min(mult, probe_multiplier) if probe_multiplier > 0 else mult
        return BayesianEdge(
            samples=n,
            wins=wins,
            losses=losses,
            avg_pnl=avg,
            total_pnl=total,
            posterior_pi=pi_hat,
            prob_profitable=prob_prof,
            kelly_fraction=kelly,
            size_multiplier=max(min_mult, mult),
            allowed=True,
            reason=(
                f"BAYES PROBE: n={n}/{min_samples} π̂={pi_hat:.2f} "
                f"P(profit)={prob_prof:.0%} f*={kelly:.1%} → ×{mult:.2f}"
            ),
        )

    if prob_prof < min_prob_profitable:
        return BayesianEdge(
            samples=n,
            wins=wins,
            losses=losses,
            avg_pnl=avg,
            total_pnl=total,
            posterior_pi=pi_hat,
            prob_profitable=prob_prof,
            kelly_fraction=kelly,
            size_multiplier=0.0,
            allowed=False,
            reason=(
                f"BAYES SKIP: P(profit)={prob_prof:.0%} < {min_prob_profitable:.0%} "
                f"(π̂={pi_hat:.2f}, avg=${avg:.4f}, n={n})"
            ),
        )

    if kelly < min_kelly and avg <= 0:
        return BayesianEdge(
            samples=n,
            wins=wins,
            losses=losses,
            avg_pnl=avg,
            total_pnl=total,
            posterior_pi=pi_hat,
            prob_profitable=prob_prof,
            kelly_fraction=kelly,
            size_multiplier=0.0,
            allowed=False,
            reason=(
                f"BAYES SKIP: Kelly f*={kelly:.2%} < {min_kelly:.2%} at price {entry_price:.2f}"
            ),
        )

    if kelly < min_kelly:
        mult = min_mult

    return BayesianEdge(
        samples=n,
        wins=wins,
        losses=losses,
        avg_pnl=avg,
        total_pnl=total,
        posterior_pi=pi_hat,
        prob_profitable=prob_prof,
        kelly_fraction=kelly,
        size_multiplier=mult,
        allowed=True,
        reason=(
            f"BAYES EDGE: π̂={pi_hat:.2f} P(profit)={prob_prof:.0%} "
            f"Kelly f*={kelly:.1%} → size ×{mult:.2f} (n={n})"
        ),
    )
