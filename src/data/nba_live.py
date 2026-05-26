"""Live NBA game-state poller.

Two backends:

* Primary: ``cdn.nba.com`` Akamai-CDN'd JSON, the same feed the NBA's own
  apps consume (~1.9s vs broadcast). No auth, no key, no Akamai TLS issues
  (those are only on ``stats.nba.com``).
* Fallback: ESPN's public scoreboard. Same latency tier (~3.7s), different
  network path, no auth.

We use the fallback only after the primary fails twice in a row, so the
common case is one HTTP fetch every ``ttl_seconds`` against cdn.nba.com.

Schema notes (snapshotted in tests so we don't depend on docs that change):

cdn.nba.com today's scoreboard::

    {"scoreboard": {"gameDate": "2026-05-25", "games": [
        {"gameId": "0042400301", "gameStatus": 2, "period": 3,
         "gameClock": "PT05M23.00S",
         "homeTeam": {"teamTricode": "CLE", "score": 65},
         "awayTeam": {"teamTricode": "NYK", "score": 60}}]}}

ESPN scoreboard::

    {"events": [{"id": "...", "competitions": [{"status": {"period": 3,
       "clock": 323.0, "type": {"state": "in", "description": "In Progress",
       "detail": "5:23 - 3rd Quarter"}},
       "competitors": [{"homeAway":"home","team":{"abbreviation":"CLE"},"score":"65"},
                       {"homeAway":"away","team":{"abbreviation":"NYK"},"score":"60"}]}]}]}
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Endpoints

CDN_NBA_SCOREBOARD = (
    "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
)
CDN_NBA_BOXSCORE = (
    "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
)
ESPN_NBA_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)

# ---------------------------------------------------------------------------
# Game-time constants

REGULATION_PERIOD_SECONDS = 720.0  # 12-minute quarters
OT_PERIOD_SECONDS = 300.0  # 5-minute overtime
REGULATION_TOTAL_SECONDS = 4 * REGULATION_PERIOD_SECONDS  # 2880s

# ---------------------------------------------------------------------------
# Kalshi event-ticker decoding

# "26MAY25NYKCLE" -> year=2026, month=MAY, day=25, away=NYK, home=CLE
_KALSHI_DATE_TEAM = re.compile(
    r"(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})(?P<away>[A-Z]{3})(?P<home>[A-Z]{3})",
    re.I,
)
_MONTH_LOOKUP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# ---------------------------------------------------------------------------
# Status labels


GAME_STATUS_LIVE = "live"
GAME_STATUS_HALFTIME = "halftime"
GAME_STATUS_PREGAME = "pregame"
GAME_STATUS_FINAL = "final"
GAME_STATUS_UNKNOWN = "unknown"


@dataclass
class NBAGameState:
    """Snapshot of a live NBA game's clock, score, and pace."""

    game_id: str
    home_tricode: str
    away_tricode: str
    home_score: int
    away_score: int
    period: int  # 1-4 regulation, 5+ OT
    clock_seconds_remaining: float  # in current period
    seconds_elapsed_total: float
    seconds_remaining_total: float
    status: str  # "live" | "halftime" | "pregame" | "final" | "unknown"
    source: str  # "cdn.nba.com" | "espn"
    raw_status_text: str = ""  # original status string from feed (debugging)

    @property
    def total_score(self) -> int:
        return int(self.home_score) + int(self.away_score)

    @property
    def score_diff(self) -> int:
        return abs(int(self.home_score) - int(self.away_score))

    @property
    def pace_per_min(self) -> float:
        """Total points per minute elapsed since tipoff. 0.0 before tipoff."""
        minutes = self.seconds_elapsed_total / 60.0
        if minutes <= 0:
            return 0.0
        return self.total_score / minutes


# ---------------------------------------------------------------------------
# Pure-function parsers (testable without network)


def parse_iso_clock(value: Any) -> float:
    """Parse an ISO-8601 duration like ``PT05M23.00S`` or ``PT0M0.00S`` to seconds.

    Falls back to 0.0 for empty / unrecognized values. Bare numeric strings or
    floats (ESPN style) are returned as-is.
    """
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().upper()
    if not s:
        return 0.0
    # ESPN sometimes returns "5:23" (mm:ss).
    if ":" in s and not s.startswith("PT"):
        try:
            mins, secs = s.split(":", 1)
            return float(mins) * 60 + float(secs)
        except ValueError:
            return 0.0
    if not s.startswith("PT"):
        # Last-ditch: numeric string in seconds
        try:
            return float(s)
        except ValueError:
            return 0.0
    body = s[2:]
    minutes = 0.0
    seconds = 0.0
    m = re.search(r"(\d+(?:\.\d+)?)M", body)
    if m:
        minutes = float(m.group(1))
    sm = re.search(r"(\d+(?:\.\d+)?)S", body)
    if sm:
        seconds = float(sm.group(1))
    return minutes * 60 + seconds


def parse_kalshi_event(ticker_or_event: str) -> Optional[dict]:
    """Decode a Kalshi NBA ticker / event ticker into ``{date, away, home}``.

    Returns ``None`` if the ticker doesn't contain a YYMMMDD<AWAY><HOME> token.
    Accepts both the full ticker (``KXNBATOTAL-26MAY25NYKCLE-216``) and the
    event ticker (``KXNBATOTAL-26MAY25NYKCLE``).
    """
    if not ticker_or_event:
        return None
    match = _KALSHI_DATE_TEAM.search(str(ticker_or_event).upper())
    if not match:
        return None
    yy = int(match.group("yy"))
    mon = _MONTH_LOOKUP.get(match.group("mon").upper())
    dd = int(match.group("dd"))
    if not mon:
        return None
    # Two-digit year window: 00-69 -> 2000-2069, 70-99 -> 1970-1999. Kalshi
    # only operates in the 2020s+, so this is a safe convention.
    year = 2000 + yy if yy < 70 else 1900 + yy
    return {
        "date": f"{year:04d}-{mon:02d}-{dd:02d}",
        "away": match.group("away").upper(),
        "home": match.group("home").upper(),
    }


def _seconds_elapsed_for(period: int, clock_remaining: float) -> tuple[float, float]:
    """Return (elapsed_total, remaining_total) given period + clock-in-period."""
    period = max(1, int(period))
    if period <= 4:
        full_prior = (period - 1) * REGULATION_PERIOD_SECONDS
        in_period_elapsed = REGULATION_PERIOD_SECONDS - clock_remaining
        elapsed = full_prior + in_period_elapsed
        remaining_in_period = clock_remaining
        remaining_after = (4 - period) * REGULATION_PERIOD_SECONDS
        # Treat OT as outside the "default remaining" — once regulation ends
        # we'll grow the elapsed accordingly when period >= 5.
        return elapsed, remaining_in_period + remaining_after
    # Overtime
    full_reg = REGULATION_TOTAL_SECONDS
    ot_completed = (period - 5) * OT_PERIOD_SECONDS
    in_period_elapsed = OT_PERIOD_SECONDS - clock_remaining
    elapsed = full_reg + ot_completed + in_period_elapsed
    remaining = clock_remaining  # we don't try to predict more OTs
    return elapsed, remaining


def parse_cdn_game(game: dict[str, Any]) -> Optional[NBAGameState]:
    """Convert a single ``games[]`` entry from cdn.nba.com into NBAGameState."""
    if not isinstance(game, dict):
        return None
    game_id = str(game.get("gameId") or "")
    home = game.get("homeTeam") or {}
    away = game.get("awayTeam") or {}
    home_tri = str(home.get("teamTricode") or "").upper()
    away_tri = str(away.get("teamTricode") or "").upper()
    home_score = int(home.get("score") or 0)
    away_score = int(away.get("score") or 0)
    period = int(game.get("period") or 0)
    clock_remaining = parse_iso_clock(game.get("gameClock"))
    status_text = str(game.get("gameStatusText") or "")
    raw_status = int(game.get("gameStatus") or 0)

    status = GAME_STATUS_UNKNOWN
    if raw_status == 1:
        status = GAME_STATUS_PREGAME
    elif raw_status == 3:
        status = GAME_STATUS_FINAL
    elif raw_status == 2:
        status = GAME_STATUS_LIVE
        if "HALFTIME" in status_text.upper() or "HALF" in status_text.upper() and "END" in status_text.upper():
            status = GAME_STATUS_HALFTIME
        elif period == 2 and clock_remaining <= 0:
            status = GAME_STATUS_HALFTIME

    if status == GAME_STATUS_HALFTIME:
        elapsed = 2 * REGULATION_PERIOD_SECONDS
        remaining = 2 * REGULATION_PERIOD_SECONDS
    elif status == GAME_STATUS_PREGAME or period <= 0:
        elapsed = 0.0
        remaining = REGULATION_TOTAL_SECONDS
    elif status == GAME_STATUS_FINAL:
        # Treat as fully elapsed; remaining=0 so totals strategy bails out.
        elapsed = max(REGULATION_TOTAL_SECONDS, period * REGULATION_PERIOD_SECONDS)
        remaining = 0.0
    else:
        elapsed, remaining = _seconds_elapsed_for(period, clock_remaining)

    return NBAGameState(
        game_id=game_id,
        home_tricode=home_tri,
        away_tricode=away_tri,
        home_score=home_score,
        away_score=away_score,
        period=period,
        clock_seconds_remaining=clock_remaining,
        seconds_elapsed_total=elapsed,
        seconds_remaining_total=remaining,
        status=status,
        source="cdn.nba.com",
        raw_status_text=status_text,
    )


def parse_espn_event(event: dict[str, Any]) -> Optional[NBAGameState]:
    """Convert a single ``events[]`` entry from ESPN scoreboard to NBAGameState."""
    if not isinstance(event, dict):
        return None
    competitions = event.get("competitions") or []
    if not competitions:
        return None
    comp = competitions[0]
    status = comp.get("status") or {}
    type_info = status.get("type") or {}
    state = str(type_info.get("state") or "").lower()
    detail = str(type_info.get("detail") or "")
    description = str(type_info.get("description") or "")
    period = int(status.get("period") or 0)
    clock_remaining = parse_iso_clock(status.get("clock") or status.get("displayClock") or "")

    home_tri = away_tri = ""
    home_score = away_score = 0
    for c in comp.get("competitors") or []:
        side = str(c.get("homeAway") or "").lower()
        team = c.get("team") or {}
        tri = str(team.get("abbreviation") or "").upper()
        try:
            score = int(c.get("score") or 0)
        except (TypeError, ValueError):
            score = 0
        if side == "home":
            home_tri = tri
            home_score = score
        elif side == "away":
            away_tri = tri
            away_score = score

    game_status = GAME_STATUS_UNKNOWN
    if state == "pre":
        game_status = GAME_STATUS_PREGAME
    elif state == "post":
        game_status = GAME_STATUS_FINAL
    elif state == "in":
        game_status = GAME_STATUS_LIVE
        if "halftime" in description.lower() or "halftime" in detail.lower():
            game_status = GAME_STATUS_HALFTIME
        elif "end" in detail.lower() and "2nd" in detail.lower():
            game_status = GAME_STATUS_HALFTIME

    if game_status == GAME_STATUS_HALFTIME:
        elapsed = 2 * REGULATION_PERIOD_SECONDS
        remaining = 2 * REGULATION_PERIOD_SECONDS
    elif game_status == GAME_STATUS_PREGAME or period <= 0:
        elapsed = 0.0
        remaining = REGULATION_TOTAL_SECONDS
    elif game_status == GAME_STATUS_FINAL:
        elapsed = max(REGULATION_TOTAL_SECONDS, period * REGULATION_PERIOD_SECONDS)
        remaining = 0.0
    else:
        elapsed, remaining = _seconds_elapsed_for(period, clock_remaining)

    return NBAGameState(
        game_id=str(event.get("id") or ""),
        home_tricode=home_tri,
        away_tricode=away_tri,
        home_score=home_score,
        away_score=away_score,
        period=period,
        clock_seconds_remaining=clock_remaining,
        seconds_elapsed_total=elapsed,
        seconds_remaining_total=remaining,
        status=game_status,
        source="espn",
        raw_status_text=detail or description,
    )


def match_game_for_kalshi(
    games: list[NBAGameState],
    kalshi_event: str,
) -> Optional[NBAGameState]:
    """Find the NBAGameState that matches a Kalshi event ticker.

    Matching is by tricode pair; date is informational only because the daily
    scoreboard endpoint already filters to the right date.
    """
    decoded = parse_kalshi_event(kalshi_event)
    if not decoded:
        return None
    away = decoded["away"]
    home = decoded["home"]
    for g in games:
        if g.home_tricode == home and g.away_tricode == away:
            return g
        # Some Kalshi events list teams in unexpected order; accept either.
        if g.home_tricode == away and g.away_tricode == home:
            return g
    return None


# ---------------------------------------------------------------------------
# HTTP client


@dataclass
class _CachedScoreboard:
    fetched_at: float
    games: list[NBAGameState]
    source: str


class NBALiveClient:
    """Polls cdn.nba.com (with ESPN failover) for today's NBA games.

    The client caches the scoreboard for ``ttl_seconds`` so callers can ask
    repeatedly per tick without amplifying upstream load. ``get_state_for``
    is the main API: pass a Kalshi event ticker, get back an NBAGameState
    or ``None`` if no matching game is in progress.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 3.0,
        request_timeout: float = 5.0,
        primary_url: str = CDN_NBA_SCOREBOARD,
        fallback_url: str = ESPN_NBA_SCOREBOARD,
        prefer_fallback: bool = False,
        session: Optional[requests.Session] = None,
    ):
        self.ttl_seconds = float(ttl_seconds)
        self.request_timeout = float(request_timeout)
        self.primary_url = primary_url
        self.fallback_url = fallback_url
        self._session = session or requests.Session()
        # Mimic an NBA-app User-Agent so the CDN doesn't return a stripped
        # response. Real browsers/apps work fine without it but this is a
        # cheap insurance policy.
        self._session.headers.setdefault(
            "User-Agent",
            "Mozilla/5.0 (compatible; kalshi-bot/1.0; +https://kalshi.com)",
        )
        self._cache: Optional[_CachedScoreboard] = None
        self._consecutive_primary_failures = 0
        self._prefer_fallback = bool(prefer_fallback)

    # --- network ---

    def _fetch_primary(self) -> Optional[list[NBAGameState]]:
        try:
            resp = self._session.get(self.primary_url, timeout=self.request_timeout)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("cdn.nba.com scoreboard fetch failed: %s", exc)
            self._consecutive_primary_failures += 1
            return None
        scoreboard = data.get("scoreboard") or {}
        games_raw = scoreboard.get("games") or []
        games: list[NBAGameState] = []
        for g in games_raw:
            parsed = parse_cdn_game(g)
            if parsed is not None:
                games.append(parsed)
        self._consecutive_primary_failures = 0
        return games

    def _fetch_fallback(self) -> Optional[list[NBAGameState]]:
        try:
            resp = self._session.get(self.fallback_url, timeout=self.request_timeout)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("ESPN scoreboard fetch failed: %s", exc)
            return None
        events = data.get("events") or []
        games: list[NBAGameState] = []
        for e in events:
            parsed = parse_espn_event(e)
            if parsed is not None:
                games.append(parsed)
        return games

    def _refresh_cache(self) -> None:
        now = time.time()
        if self._cache and (now - self._cache.fetched_at) < self.ttl_seconds:
            return

        games: Optional[list[NBAGameState]] = None
        source = "cdn.nba.com"

        # If primary has been failing repeatedly, prefer the fallback so we
        # don't waste a fetch cycle on a known-broken endpoint.
        try_primary_first = (
            not self._prefer_fallback and self._consecutive_primary_failures < 2
        )

        if try_primary_first:
            games = self._fetch_primary()
        if games is None:
            fallback = self._fetch_fallback()
            if fallback is not None:
                games = fallback
                source = "espn"
        if games is None and not try_primary_first:
            # Try primary if we hadn't yet (recovery case)
            games = self._fetch_primary()

        if games is None:
            # Hold last good cache rather than nuking it on transient errors.
            logger.warning("All NBA score sources failed; keeping last cache")
            return
        self._cache = _CachedScoreboard(fetched_at=now, games=games, source=source)

    # --- public API ---

    def list_games(self) -> list[NBAGameState]:
        self._refresh_cache()
        return list(self._cache.games) if self._cache else []

    def get_state_for(self, kalshi_event_or_ticker: str) -> Optional[NBAGameState]:
        return match_game_for_kalshi(self.list_games(), kalshi_event_or_ticker)

    def cache_age_seconds(self) -> Optional[float]:
        if not self._cache:
            return None
        return time.time() - self._cache.fetched_at

    def current_source(self) -> Optional[str]:
        return self._cache.source if self._cache else None
