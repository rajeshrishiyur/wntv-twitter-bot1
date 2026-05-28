import logging
import time
from typing import Any, Dict, Optional, Union

from src.data.nba_live import NBAGameState
from src.data.tennis_live import TennisGameState
from src.markets.scanner import QualifiedMarket
from src.strategy.kinetic_math import HawkesEstimator, HawkesParams
from src.strategy.signals import Signal, SignalType

logger = logging.getLogger(__name__)

GameState = Union[NBAGameState, TennisGameState]

class System4KineticEngine:
    """Trading engine based on Hawkes Process momentum (Kinetic Energy)."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.estimators: Dict[str, HawkesEstimator] = {}
        self.params = HawkesParams(
            mu=float(config.get("mu", 0.033)),
            alpha=float(config.get("alpha", 0.05)),
            beta=float(config.get("beta", 0.02))
        )
        self.momentum_threshold = float(config.get("momentum_threshold", 0.15))
        self.max_entry_price = float(config.get("max_entry_price", 0.80))
        self.enabled = bool(config.get("enabled", False))
        self.sports = config.get("sports", ["nba", "atp", "wta"])
        self._rejected_until: Dict[str, float] = {}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "System4KineticEngine":
        return cls(config)

    def _get_estimator(self, event_ticker: str) -> HawkesEstimator:
        if event_ticker not in self.estimators:
            self.estimators[event_ticker] = HawkesEstimator(self.params)
        return self.estimators[event_ticker]

    def reject_entry(self, ticker: str, side: str) -> None:
        """Mark ticker briefly rejected to avoid immediate duplicate retriggers."""
        self._rejected_until[f"{ticker}:{side}"] = time.time() + 10.0

    def evaluate(
        self,
        market: QualifiedMarket,
        game_state: GameState,
    ) -> list[Signal]:
        signals: list[Signal] = []
        if not self.enabled or game_state.status not in ("live", "halftime"):
            return signals
        if self._rejected_until.get(f"{market.ticker}:yes", 0.0) > time.time():
            return signals

        if market.sport not in self.sports:
            return signals

        # System 4 targets moneyline markets to catch momentum swings
        if market.market_type != "moneyline":
            return signals

        estimator = self._get_estimator(market.event_ticker or market.ticker)
        
        # Update estimator with current game state
        elapsed = game_state.seconds_elapsed
        estimator.update(elapsed, game_state.home_score, game_state.away_score)

        diff = estimator.momentum_differential
        
        # Determine if this market is for the home team or away team
        is_home_market = False
        is_away_market = False
        
        if isinstance(game_state, NBAGameState):
            is_home_market = market.ticker.endswith(game_state.home_tricode)
            is_away_market = market.ticker.endswith(game_state.away_tricode)
        elif isinstance(game_state, TennisGameState):
            # For tennis, Kalshi tickers often end with a 3-letter abbreviation of the player's last name
            home_abbr = game_state.home_name.split()[-1][:3].upper() if game_state.home_name else "XXX"
            away_abbr = game_state.away_name.split()[-1][:3].upper() if game_state.away_name else "YYY"
            is_home_market = market.ticker.endswith(home_abbr) or market.ticker.endswith(game_state.home_name.upper())
            is_away_market = market.ticker.endswith(away_abbr) or market.ticker.endswith(game_state.away_name.upper())

        if not (is_home_market or is_away_market):
            return signals

        # Home momentum spike
        if diff > self.momentum_threshold:
            if is_home_market and market.yes_ask > 0 and market.yes_ask <= self.max_entry_price:
                signals.append(
                    Signal(
                        signal_type=SignalType.ENTER_LONG,
                        ticker=market.ticker,
                        side="yes",
                        price=market.yes_ask,
                        reason=f"Kinetic Momentum Spike (Home): {diff:.3f} > {self.momentum_threshold}",
                        pattern_type="kinetic_momentum",
                        metadata={"momentum_diff": diff, "home_score": game_state.home_score, "away_score": game_state.away_score}
                    )
                )
        # Away momentum spike
        elif diff < -self.momentum_threshold:
            if is_away_market and market.yes_ask > 0 and market.yes_ask <= self.max_entry_price:
                signals.append(
                    Signal(
                        signal_type=SignalType.ENTER_LONG,
                        ticker=market.ticker,
                        side="yes",
                        price=market.yes_ask,
                        reason=f"Kinetic Momentum Spike (Away): {diff:.3f} < {-self.momentum_threshold}",
                        pattern_type="kinetic_momentum",
                        metadata={"momentum_diff": diff, "home_score": game_state.home_score, "away_score": game_state.away_score}
                    )
                )
        
        return signals
