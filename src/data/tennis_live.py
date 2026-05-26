import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

@dataclass
class TennisGameState:
    match_id: str
    home_name: str
    away_name: str
    home_score: int  # Total games won
    away_score: int  # Total games won
    status: str      # "pre", "live", "final"
    period: int      # Current set
    source: str
    seconds_elapsed: float

class TennisLiveClient:
    """Fetches live ATP and WTA scores from ESPN."""

    def __init__(self, ttl_seconds: float = 5.0, request_timeout: float = 5.0):
        self.ttl = ttl_seconds
        self.timeout = request_timeout
        self._cache: Dict[str, Any] = {}
        self._last_fetch = 0.0
        self._match_state_cache: Dict[str, TennisGameState] = {}
        self._match_start_times: Dict[str, float] = {}

    def current_source(self) -> str:
        return "espn.com/tennis"

    def cache_age_seconds(self) -> float:
        return time.time() - self._last_fetch if self._last_fetch else 999.0

    def _fetch(self) -> None:
        now = time.time()
        if now - self._last_fetch < self.ttl:
            return

        urls = [
            "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard",
            "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard"
        ]

        all_competitions = []
        for url in urls:
            try:
                resp = requests.get(url, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                for event in data.get("events", []):
                    for group in event.get("groupings", []):
                        for comp in group.get("competitions", []):
                            all_competitions.append(comp)
            except Exception as exc:
                logger.warning(f"Failed to fetch tennis scores from {url}: {exc}")

        self._cache["competitions"] = all_competitions
        self._last_fetch = now

    def _parse_competition(self, comp: dict) -> Optional[TennisGameState]:
        try:
            match_id = comp["id"]
            status_state = comp.get("status", {}).get("type", {}).get("state", "pre")
            period = comp.get("status", {}).get("period", 1)
            
            # Map state
            if status_state == "in":
                status = "live"
            elif status_state == "post":
                status = "final"
            else:
                status = "pre"

            competitors = comp.get("competitors", [])
            if len(competitors) != 2:
                return None

            home_comp = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away_comp = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

            home_name = home_comp.get("athlete", {}).get("shortName", "").upper()
            away_name = away_comp.get("athlete", {}).get("shortName", "").upper()

            # Calculate total games won
            def get_total_games(c: dict) -> int:
                return sum(int(ls.get("value", 0)) for ls in c.get("linescores", []))

            home_games = get_total_games(home_comp)
            away_games = get_total_games(away_comp)

            # Track elapsed time for Hawkes decay
            if status == "live" and match_id not in self._match_start_times:
                self._match_start_times[match_id] = time.time()
            
            elapsed = time.time() - self._match_start_times.get(match_id, time.time()) if status == "live" else 0.0

            return TennisGameState(
                match_id=match_id,
                home_name=home_name,
                away_name=away_name,
                home_score=home_games,
                away_score=away_games,
                status=status,
                period=period,
                source="espn",
                seconds_elapsed=elapsed
            )

        except Exception as exc:
            logger.debug(f"Failed to parse tennis competition: {exc}")
            return None

    def get_state_for(self, kalshi_ticker: str) -> Optional[TennisGameState]:
        """Match a Kalshi ticker (e.g. KXATPMATCH-26MAY24BUSRUB) to an ESPN match."""
        self._fetch()
        
        ticker_upper = kalshi_ticker.upper()
        
        # Extract the player abbreviation part from the ticker
        # e.g., KXWTAMATCH-26MAY25SUNMA -> SUNMA
        parts = ticker_upper.split('-')
        players_str = ""
        if len(parts) >= 2:
            # The second part usually starts with DDMMMYY (7 chars)
            if len(parts[1]) > 7:
                players_str = parts[1][7:]
            else:
                players_str = parts[1]
        else:
            players_str = ticker_upper
            
        comps = self._cache.get("competitions", [])
        for comp in comps:
            state = self._parse_competition(comp)
            if not state:
                continue
            
            home_last = state.home_name.split()[-1].upper() if state.home_name else ""
            away_last = state.away_name.split()[-1].upper() if state.away_name else ""
            
            home_abbr = home_last[:3] if len(home_last) >= 3 else home_last
            away_abbr = away_last[:3] if len(away_last) >= 3 else away_last
            
            # Strict match: both abbreviations must be in the players_str
            # This prevents short names like "MA" from matching "MATCH" or "MAY"
            if home_abbr and away_abbr and home_abbr in players_str and away_abbr in players_str:
                return state
                
            # Fallback: if names are long enough, check the full ticker
            if len(home_last) >= 4 and len(away_last) >= 4:
                if home_last in ticker_upper and away_last in ticker_upper:
                    return state
                
        return None
