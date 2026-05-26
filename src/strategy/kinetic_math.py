import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class HawkesParams:
    mu: float = 0.033  # Base points per second (approx 2 points per minute per team)
    alpha: float = 0.05 # Jump in intensity per point scored
    beta: float = 0.02  # Decay rate (intensity halves in ~35 seconds)

class HawkesEstimator:
    """Tracks the kinetic energy (momentum) of a basketball game using Hawkes processes."""
    def __init__(self, params: HawkesParams):
        self.params = params
        self.lambda_home = params.mu
        self.lambda_away = params.mu
        self.last_update_sec: Optional[float] = None
        self.last_home_score = 0
        self.last_away_score = 0

    def update(self, elapsed_sec: float, home_score: int, away_score: int) -> None:
        if self.last_update_sec is None:
            self.last_update_sec = elapsed_sec
            self.last_home_score = home_score
            self.last_away_score = away_score
            return

        dt = elapsed_sec - self.last_update_sec
        if dt <= 0:
            return

        home_pts = max(0, home_score - self.last_home_score)
        away_pts = max(0, away_score - self.last_away_score)

        decay = math.exp(-self.params.beta * dt)
        
        self.lambda_home = self.params.mu + (self.lambda_home - self.params.mu) * decay + self.params.alpha * home_pts
        self.lambda_away = self.params.mu + (self.lambda_away - self.params.mu) * decay + self.params.alpha * away_pts

        self.last_update_sec = elapsed_sec
        self.last_home_score = home_score
        self.last_away_score = away_score

    @property
    def total_kinetic_energy(self) -> float:
        """Total scoring intensity of the game."""
        return self.lambda_home + self.lambda_away

    @property
    def momentum_differential(self) -> float:
        """Positive means Home has momentum, Negative means Away has momentum."""
        return self.lambda_home - self.lambda_away
