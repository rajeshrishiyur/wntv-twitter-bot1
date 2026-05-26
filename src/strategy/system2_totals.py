"""System 2: NBA totals fair-value strategy.

Sits next to :class:`System1Engine` and is selected per-market by the trading
engine when ``market.market_type == "totals"`` and the sport is NBA.

The strategy is **stateless w.r.t. price action** (no patterns, no peaks). Per
poll it just compares the model's fair probability for the strike's bucket
against the Kalshi quote and emits a Signal if there's edge. Position
bookkeeping is delegated entirely to the broker via the existing
``ENTER_LONG`` / ``EXIT`` signal protocol.

Why a separate strategy?
  * Totals don't form 2B / bull-flag patterns the way moneylines do — pace
    extrapolation is the right primitive.
  * The opportunity is largest post-halftime when realized pace constrains the
    distribution; the user has reported this empirically.

Reuses without modification:
  * ``Signal`` / ``SignalType`` plumbing
  * Broker-side cooldowns, risk caps, learning gate, persistence
  * Engine's ``reject_entry`` rollback hook (we expose a no-op)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from src.data.nba_live import NBAGameState
from src.markets.scanner import QualifiedMarket
from src.strategy.signals import Signal, SignalType
from src.strategy.totals_fair_value import (
    FairValueResult,
    PaceAdjConfig,
    bucket_bounds,
    fair_p_total_in_range,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-position state


class TotalsState(str, Enum):
    FLAT = "FLAT"
    IN_POSITION_YES = "IN_POSITION_YES"
    IN_POSITION_NO = "IN_POSITION_NO"


@dataclass
class _TotalsPositionState:
    ticker: str
    state: TotalsState = TotalsState.FLAT
    entry_price: Optional[float] = None
    entry_fair_p: Optional[float] = None
    entry_pace_adj: Optional[float] = None
    entry_expected_finish: Optional[float] = None


# ---------------------------------------------------------------------------
# The engine


@dataclass
class System2TotalsEngine:
    """Edge-driven entries / exits for NBA totals markets.

    All knobs are configured from ``strategy.system2_totals`` in config.yaml.
    """

    min_edge: float = 0.04
    """Edge in dollars required to fire an entry (e.g. 0.04 = 4 cents)."""

    min_minutes_elapsed: float = 6.0
    """Don't trade until at least this much game time has elapsed.

    Pace projection is unstable in the first few minutes. If
    ``enable_after_halftime_only`` is True this is effectively superseded.
    """

    enable_after_halftime_only: bool = True
    """If True, only emit signals once the game has reached halftime."""

    sigma_per_min: float = 1.6
    """Residual stdev of total points per minute remaining (calibrated)."""

    max_yes_entry_price: float = 0.85
    """Cap entry price on YES side — never buy a near-certain bucket."""

    max_no_entry_price: float = 0.85
    """Cap entry price on NO side."""

    edge_collapse_exit_threshold: float = 0.01
    """Exit when current edge in our favor falls below this (cents)."""

    adverse_sigma_exit_threshold: float = 2.0
    """Exit when expected_finish has drifted >= N sigmas against us."""

    hard_time_exit_seconds: float = 60.0
    """Force exit when less than this many seconds remain on the clock."""

    pace_adj_cfg: PaceAdjConfig = field(default_factory=PaceAdjConfig)

    _position_states: dict[str, _TotalsPositionState] = field(default_factory=dict)

    # ----- helpers ------------------------------------------------------

    def _key(self, ticker: str) -> str:
        return ticker

    def _get_position_state(self, ticker: str) -> _TotalsPositionState:
        key = self._key(ticker)
        if key not in self._position_states:
            self._position_states[key] = _TotalsPositionState(ticker=ticker)
        return self._position_states[key]

    def _trading_window_open(self, gs: NBAGameState) -> bool:
        if gs.status not in ("live", "halftime"):
            return False
        if self.enable_after_halftime_only and gs.seconds_elapsed_total < 1440.0:
            return False
        if gs.seconds_elapsed_total < self.min_minutes_elapsed * 60.0:
            return False
        if gs.seconds_remaining_total <= 0:
            return False
        return True

    def reject_entry(self, ticker: str, side: str) -> None:
        """Roll back IN_POSITION state if the broker rejects an entry.

        Mirrors ``System1Engine.reject_entry`` so the engine's broker-rejection
        rollback path works against this strategy too.
        """
        st = self._position_states.get(self._key(ticker))
        if st is None or st.state == TotalsState.FLAT:
            return
        st.state = TotalsState.FLAT
        st.entry_price = None
        st.entry_fair_p = None
        st.entry_pace_adj = None
        st.entry_expected_finish = None

    # ----- main entry point --------------------------------------------

    def evaluate(
        self,
        market: QualifiedMarket,
        game_state: NBAGameState,
        ladder_strikes: Optional[list[float]] = None,
    ) -> list[Signal]:
        """Return signals for one totals market based on current game state.

        ``ladder_strikes`` is the full set of strikes for this event (used to
        derive bucket bounds). If None or empty, we fall back to a 3-point
        bucket centred on this market's strike.
        """
        signals: list[Signal] = []

        if market.totals_strike is None:
            return signals
        if market.yes_ask <= 0 or market.yes_ask >= 1:
            # No valid quote — skip.
            return signals

        gs = game_state
        if not self._trading_window_open(gs):
            return signals

        low, high = bucket_bounds(market.totals_strike, ladder_strikes or [])
        # Compute fair value for this bucket
        fv = fair_p_total_in_range(
            total_so_far=gs.total_score,
            pace_per_min=gs.pace_per_min,
            seconds_remaining_total=gs.seconds_remaining_total,
            seconds_elapsed_total=gs.seconds_elapsed_total,
            score_diff=gs.score_diff,
            period=gs.period,
            strike_low=low,
            strike_high=high,
            sigma_per_min=self.sigma_per_min,
            pace_adj_cfg=self.pace_adj_cfg,
        )

        pos = self._get_position_state(market.ticker)
        # Hard time exit — bail before either entry or exit logic.
        if (
            pos.state != TotalsState.FLAT
            and gs.seconds_remaining_total <= self.hard_time_exit_seconds
        ):
            signals.append(
                self._exit_signal(market, pos, fv, reason=f"hard_time_exit({gs.seconds_remaining_total:.0f}s)")
            )
            return signals

        if pos.state == TotalsState.FLAT:
            entry_signal = self._maybe_enter(market, gs, fv)
            if entry_signal is not None:
                signals.append(entry_signal)
        else:
            exit_signal = self._maybe_exit(market, gs, fv, pos)
            if exit_signal is not None:
                signals.append(exit_signal)

        return signals

    # ----- entry / exit logic ------------------------------------------

    def _maybe_enter(
        self,
        market: QualifiedMarket,
        gs: NBAGameState,
        fv: FairValueResult,
    ) -> Optional[Signal]:
        # YES side: buy if model thinks bucket is more likely than market.
        edge_yes = fv.fair_p - market.yes_ask
        # NO side: buy NO at price (1 - yes_bid). Model's prob of NO = 1 - fair_p.
        no_ask = 1.0 - market.yes_bid if market.yes_bid > 0 else 1.0
        edge_no = (1.0 - fv.fair_p) - no_ask

        if (
            edge_yes >= self.min_edge
            and market.yes_ask <= self.max_yes_entry_price
        ):
            pos = self._get_position_state(market.ticker)
            pos.state = TotalsState.IN_POSITION_YES
            pos.entry_price = market.yes_ask
            pos.entry_fair_p = fv.fair_p
            pos.entry_pace_adj = fv.pace_adj
            pos.entry_expected_finish = fv.expected_finish
            return Signal(
                signal_type=SignalType.ENTER_LONG,
                ticker=market.ticker,
                side="yes",
                price=market.yes_ask,
                reason=(
                    f"totals fair_p={fv.fair_p:.3f} > yes_ask={market.yes_ask:.3f} "
                    f"(edge {edge_yes:.3f}); bucket [{fv.bucket_low:.0f},{fv.bucket_high:.0f}); "
                    f"E[total]={fv.expected_finish:.1f}"
                ),
                pattern_type="totals_fair_value",
                metadata=self._signal_meta(market, gs, fv, edge=edge_yes, side="yes"),
            )

        if edge_no >= self.min_edge and no_ask <= self.max_no_entry_price:
            pos = self._get_position_state(market.ticker)
            pos.state = TotalsState.IN_POSITION_NO
            pos.entry_price = no_ask
            pos.entry_fair_p = fv.fair_p
            pos.entry_pace_adj = fv.pace_adj
            pos.entry_expected_finish = fv.expected_finish
            return Signal(
                signal_type=SignalType.ENTER_LONG,
                ticker=market.ticker,
                side="no",
                price=no_ask,
                reason=(
                    f"totals fair_p={fv.fair_p:.3f} -> P(no)={1 - fv.fair_p:.3f} > "
                    f"no_ask={no_ask:.3f} (edge {edge_no:.3f}); "
                    f"bucket [{fv.bucket_low:.0f},{fv.bucket_high:.0f}); "
                    f"E[total]={fv.expected_finish:.1f}"
                ),
                pattern_type="totals_fair_value",
                metadata=self._signal_meta(market, gs, fv, edge=edge_no, side="no"),
            )

        return None

    def _maybe_exit(
        self,
        market: QualifiedMarket,
        gs: NBAGameState,
        fv: FairValueResult,
        pos: _TotalsPositionState,
    ) -> Optional[Signal]:
        if pos.state == TotalsState.IN_POSITION_YES:
            current_edge = fv.fair_p - market.yes_ask
            side = "yes"
        else:
            no_ask = 1.0 - market.yes_bid if market.yes_bid > 0 else 1.0
            current_edge = (1.0 - fv.fair_p) - no_ask
            side = "no"

        # Edge collapse: model no longer thinks we have meaningful edge.
        if current_edge < self.edge_collapse_exit_threshold:
            return self._exit_signal(
                market,
                pos,
                fv,
                reason=f"edge_collapse({current_edge:.3f} < {self.edge_collapse_exit_threshold:.3f})",
                side_override=side,
            )

        # Adverse pace drift: expected_finish has moved away from our entry by
        # >= N sigmas (given current sigma). For YES this means E[total] moved
        # out of the bucket; for NO this means E[total] moved into the bucket.
        if pos.entry_expected_finish is not None and fv.sigma > 0:
            drift = fv.expected_finish - pos.entry_expected_finish
            if pos.state == TotalsState.IN_POSITION_YES:
                # Bad if E[total] dropped below the bucket or rose above it
                bad_drift_low = fv.expected_finish < fv.bucket_low - self.adverse_sigma_exit_threshold * fv.sigma
                bad_drift_high = fv.expected_finish > fv.bucket_high + self.adverse_sigma_exit_threshold * fv.sigma
                if bad_drift_low or bad_drift_high:
                    return self._exit_signal(
                        market,
                        pos,
                        fv,
                        reason=f"adverse_pace_drift({drift:+.1f}, sigma={fv.sigma:.1f})",
                        side_override=side,
                    )
            else:  # IN_POSITION_NO
                # Bad if E[total] moved INTO the bucket centre
                if fv.bucket_low <= fv.expected_finish < fv.bucket_high:
                    # Confidence-aware: only exit if we're well inside the bucket
                    bucket_centre = (fv.bucket_low + fv.bucket_high) / 2.0
                    inside_dist = abs(fv.expected_finish - bucket_centre)
                    if inside_dist < self.adverse_sigma_exit_threshold * fv.sigma:
                        return self._exit_signal(
                            market,
                            pos,
                            fv,
                            reason=f"adverse_pace_drift_into_bucket(E={fv.expected_finish:.1f})",
                            side_override=side,
                        )

        return None

    def _exit_signal(
        self,
        market: QualifiedMarket,
        pos: _TotalsPositionState,
        fv: FairValueResult,
        *,
        reason: str,
        side_override: Optional[str] = None,
    ) -> Signal:
        side = side_override or (
            "yes" if pos.state == TotalsState.IN_POSITION_YES else "no"
        )
        # Always exit at the *liquidating* side's mid (yes_bid for YES, 1-yes_ask for NO).
        if side == "yes":
            exit_price = market.yes_bid if market.yes_bid > 0 else market.last_price
        else:
            exit_price = (1.0 - market.yes_ask) if market.yes_ask > 0 else market.last_price

        # Reset state; broker will book the close.
        pos.state = TotalsState.FLAT
        pos.entry_price = None
        pos.entry_fair_p = None
        pos.entry_pace_adj = None
        pos.entry_expected_finish = None

        return Signal(
            signal_type=SignalType.EXIT,
            ticker=market.ticker,
            side=side,
            price=float(exit_price),
            reason=f"totals_exit: {reason}",
            pattern_type="totals_fair_value",
            metadata={
                "fair_p": fv.fair_p,
                "expected_finish": fv.expected_finish,
                "sigma": fv.sigma,
                "pace_adj": fv.pace_adj,
                "bucket_low": fv.bucket_low,
                "bucket_high": fv.bucket_high,
                "exit_reason": reason,
            },
        )

    # ----- diagnostics --------------------------------------------------

    def _signal_meta(
        self,
        market: QualifiedMarket,
        gs: NBAGameState,
        fv: FairValueResult,
        *,
        edge: float,
        side: str,
    ) -> dict:
        return {
            "strike": market.totals_strike,
            "bucket_low": fv.bucket_low,
            "bucket_high": fv.bucket_high,
            "fair_p": fv.fair_p,
            "expected_finish": fv.expected_finish,
            "sigma": fv.sigma,
            "pace_adj": fv.pace_adj,
            "edge": edge,
            "side": side,
            "game_state": {
                "score": [gs.away_score, gs.home_score],
                "tricodes": [gs.away_tricode, gs.home_tricode],
                "period": gs.period,
                "clock_remaining": gs.clock_seconds_remaining,
                "elapsed_total": gs.seconds_elapsed_total,
                "remaining_total": gs.seconds_remaining_total,
                "pace_per_min": gs.pace_per_min,
                "status": gs.status,
                "source": gs.source,
            },
            "evaluated_at": time.time(),
        }

    # ----- utility for dashboard / observation -------------------------

    def fair_value_snapshot(
        self,
        market: QualifiedMarket,
        game_state: NBAGameState,
        ladder_strikes: Optional[list[float]] = None,
    ) -> Optional[FairValueResult]:
        """Return the FairValueResult for a market without emitting signals.

        Used by ``/api/totals`` for the dashboard panel and by the calibration
        loop to log observations.
        """
        if market.totals_strike is None:
            return None
        low, high = bucket_bounds(market.totals_strike, ladder_strikes or [])
        return fair_p_total_in_range(
            total_so_far=game_state.total_score,
            pace_per_min=game_state.pace_per_min,
            seconds_remaining_total=game_state.seconds_remaining_total,
            seconds_elapsed_total=game_state.seconds_elapsed_total,
            score_diff=game_state.score_diff,
            period=game_state.period,
            strike_low=low,
            strike_high=high,
            sigma_per_min=self.sigma_per_min,
            pace_adj_cfg=self.pace_adj_cfg,
        )

    @classmethod
    def from_config(cls, cfg: dict) -> "System2TotalsEngine":
        """Build from a ``strategy.system2_totals`` dict (config.yaml)."""
        cfg = cfg or {}
        pace_cfg_raw = cfg.get("pace_adj") or {}
        pace_cfg = PaceAdjConfig(
            garbage_time_threshold_pts=float(
                pace_cfg_raw.get("garbage_time_threshold_pts", 18.0)
            ),
            garbage_time_window_seconds=float(
                pace_cfg_raw.get("garbage_time_window_seconds", 360.0)
            ),
            garbage_time_factor=float(pace_cfg_raw.get("garbage_time_factor", 0.70)),
            clutch_threshold_pts=float(pace_cfg_raw.get("clutch_threshold_pts", 8.0)),
            clutch_window_seconds=float(pace_cfg_raw.get("clutch_window_seconds", 180.0)),
            clutch_factor=float(pace_cfg_raw.get("clutch_factor", 1.30)),
            second_half_lift=float(pace_cfg_raw.get("second_half_lift", 1.04)),
        )
        return cls(
            min_edge=float(cfg.get("min_edge", 0.04)),
            min_minutes_elapsed=float(cfg.get("min_minutes_elapsed", 6.0)),
            enable_after_halftime_only=bool(
                cfg.get("enable_after_halftime_only", True)
            ),
            sigma_per_min=float(cfg.get("sigma_per_min", 1.6)),
            max_yes_entry_price=float(cfg.get("max_position_yes_price", 0.85)),
            max_no_entry_price=float(cfg.get("max_position_no_price", 0.85)),
            edge_collapse_exit_threshold=float(
                cfg.get("edge_collapse_exit_threshold", 0.01)
            ),
            adverse_sigma_exit_threshold=float(
                cfg.get("adverse_sigma_exit_threshold", 2.0)
            ),
            hard_time_exit_seconds=float(cfg.get("hard_time_exit_seconds", 60.0)),
            pace_adj_cfg=pace_cfg,
        )
