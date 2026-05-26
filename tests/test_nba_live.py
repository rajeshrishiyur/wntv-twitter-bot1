"""Unit tests for src.data.nba_live — pure parsers + Kalshi event mapping."""

from __future__ import annotations

import pytest

from src.data.nba_live import (
    GAME_STATUS_FINAL,
    GAME_STATUS_HALFTIME,
    GAME_STATUS_LIVE,
    GAME_STATUS_PREGAME,
    NBAGameState,
    REGULATION_PERIOD_SECONDS,
    REGULATION_TOTAL_SECONDS,
    _seconds_elapsed_for,
    match_game_for_kalshi,
    parse_cdn_game,
    parse_espn_event,
    parse_iso_clock,
    parse_kalshi_event,
)


# ---------------------------------------------------------------------------
# parse_iso_clock


def test_iso_clock_full_minutes_and_seconds():
    assert parse_iso_clock("PT05M23.00S") == pytest.approx(323.0)


def test_iso_clock_zero():
    assert parse_iso_clock("PT0M0.00S") == 0.0


def test_iso_clock_seconds_only():
    assert parse_iso_clock("PT47.5S") == pytest.approx(47.5)


def test_iso_clock_mm_ss_fallback():
    assert parse_iso_clock("5:23") == pytest.approx(323.0)


def test_iso_clock_numeric_string():
    assert parse_iso_clock("300") == 300.0


def test_iso_clock_numeric_passthrough():
    assert parse_iso_clock(180.0) == 180.0


def test_iso_clock_empty_returns_zero():
    assert parse_iso_clock("") == 0.0
    assert parse_iso_clock(None) == 0.0


# ---------------------------------------------------------------------------
# parse_kalshi_event


def test_parse_kalshi_event_basic():
    decoded = parse_kalshi_event("KXNBATOTAL-26MAY25NYKCLE-216")
    assert decoded == {"date": "2026-05-25", "away": "NYK", "home": "CLE"}


def test_parse_kalshi_event_no_strike_suffix():
    decoded = parse_kalshi_event("KXNBAGAME-26MAY25NYKCLE")
    assert decoded["away"] == "NYK"
    assert decoded["home"] == "CLE"


def test_parse_kalshi_event_invalid_returns_none():
    assert parse_kalshi_event("garbage") is None
    assert parse_kalshi_event("") is None
    assert parse_kalshi_event("KXNBA-2026CHAMP-BOS") is None


# ---------------------------------------------------------------------------
# _seconds_elapsed_for


def test_elapsed_q3_5_23_remaining():
    elapsed, remaining = _seconds_elapsed_for(3, 323.0)
    assert elapsed == pytest.approx(1837.0)
    # Remaining = 5:23 in Q3 + full Q4 = 323 + 720 = 1043
    assert remaining == pytest.approx(1043.0)


def test_elapsed_q2_end_is_halftime():
    elapsed, remaining = _seconds_elapsed_for(2, 0.0)
    assert elapsed == 2 * REGULATION_PERIOD_SECONDS
    assert remaining == 2 * REGULATION_PERIOD_SECONDS


def test_elapsed_overtime():
    elapsed, remaining = _seconds_elapsed_for(5, 180.0)
    # Reg done (2880) + 2 min into OT1 (120s) = 3000
    assert elapsed == pytest.approx(REGULATION_TOTAL_SECONDS + 120.0)
    assert remaining == pytest.approx(180.0)


# ---------------------------------------------------------------------------
# CDN game parser


def _cdn_game_live_q3() -> dict:
    return {
        "gameId": "0042400301",
        "gameStatus": 2,
        "gameStatusText": "Q3 5:23",
        "period": 3,
        "gameClock": "PT05M23.00S",
        "homeTeam": {"teamTricode": "CLE", "score": 65},
        "awayTeam": {"teamTricode": "NYK", "score": 60},
    }


def test_parse_cdn_live_mid_q3():
    state = parse_cdn_game(_cdn_game_live_q3())
    assert state is not None
    assert state.status == GAME_STATUS_LIVE
    assert state.home_tricode == "CLE"
    assert state.away_tricode == "NYK"
    assert state.total_score == 125
    assert state.period == 3
    assert state.seconds_elapsed_total == pytest.approx(1837.0)
    assert state.seconds_remaining_total == pytest.approx(1043.0)
    assert state.pace_per_min == pytest.approx(125 / (1837.0 / 60.0))
    assert state.source == "cdn.nba.com"


def test_parse_cdn_halftime_explicit():
    game = _cdn_game_live_q3()
    game["gameStatusText"] = "Halftime"
    game["period"] = 2
    game["gameClock"] = "PT0M0.00S"
    state = parse_cdn_game(game)
    assert state.status == GAME_STATUS_HALFTIME
    # Halftime forces elapsed/remaining to exactly 24/24 minutes
    assert state.seconds_elapsed_total == 1440.0
    assert state.seconds_remaining_total == 1440.0


def test_parse_cdn_pregame():
    game = {
        "gameId": "0042400999",
        "gameStatus": 1,
        "gameStatusText": "7:00 pm ET",
        "period": 0,
        "gameClock": "",
        "homeTeam": {"teamTricode": "BOS", "score": 0},
        "awayTeam": {"teamTricode": "MIA", "score": 0},
    }
    state = parse_cdn_game(game)
    assert state.status == GAME_STATUS_PREGAME
    assert state.seconds_elapsed_total == 0.0


def test_parse_cdn_final():
    game = _cdn_game_live_q3()
    game["gameStatus"] = 3
    game["gameStatusText"] = "Final"
    game["period"] = 4
    game["gameClock"] = "PT0M0.00S"
    state = parse_cdn_game(game)
    assert state.status == GAME_STATUS_FINAL
    assert state.seconds_remaining_total == 0.0


# ---------------------------------------------------------------------------
# ESPN parser


def _espn_event_live_q3() -> dict:
    return {
        "id": "401234567",
        "competitions": [
            {
                "status": {
                    "period": 3,
                    "clock": 323.0,
                    "displayClock": "5:23",
                    "type": {
                        "state": "in",
                        "completed": False,
                        "description": "In Progress",
                        "detail": "5:23 - 3rd Quarter",
                    },
                },
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "CLE"}, "score": "65"},
                    {"homeAway": "away", "team": {"abbreviation": "NYK"}, "score": "60"},
                ],
            }
        ],
    }


def test_parse_espn_live_mid_q3():
    state = parse_espn_event(_espn_event_live_q3())
    assert state is not None
    assert state.status == GAME_STATUS_LIVE
    assert state.home_tricode == "CLE"
    assert state.away_tricode == "NYK"
    assert state.total_score == 125
    assert state.seconds_elapsed_total == pytest.approx(1837.0)
    assert state.source == "espn"


def test_parse_espn_halftime():
    event = _espn_event_live_q3()
    event["competitions"][0]["status"]["period"] = 2
    event["competitions"][0]["status"]["clock"] = 0.0
    event["competitions"][0]["status"]["type"]["description"] = "Halftime"
    event["competitions"][0]["status"]["type"]["detail"] = "Halftime"
    state = parse_espn_event(event)
    assert state.status == GAME_STATUS_HALFTIME
    assert state.seconds_elapsed_total == 1440.0


def test_parse_espn_pregame():
    event = {
        "id": "401234568",
        "competitions": [
            {
                "status": {
                    "period": 0,
                    "clock": 0,
                    "type": {"state": "pre", "description": "Scheduled", "detail": ""},
                },
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "BOS"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "MIA"}, "score": "0"},
                ],
            }
        ],
    }
    state = parse_espn_event(event)
    assert state.status == GAME_STATUS_PREGAME


# ---------------------------------------------------------------------------
# Kalshi -> game matching


def _state(home: str, away: str, score=(0, 0)) -> NBAGameState:
    return NBAGameState(
        game_id="g",
        home_tricode=home,
        away_tricode=away,
        home_score=score[0],
        away_score=score[1],
        period=1,
        clock_seconds_remaining=720.0,
        seconds_elapsed_total=0.0,
        seconds_remaining_total=2880.0,
        status=GAME_STATUS_LIVE,
        source="cdn.nba.com",
    )


def test_match_game_by_tricodes():
    games = [_state("CLE", "NYK"), _state("LAL", "BOS")]
    found = match_game_for_kalshi(games, "KXNBATOTAL-26MAY25NYKCLE-216")
    assert found is not None
    assert found.home_tricode == "CLE"


def test_match_game_swapped_order():
    """Tolerate Kalshi placing teams in either order in the event ticker."""
    games = [_state("NYK", "CLE")]
    found = match_game_for_kalshi(games, "KXNBATOTAL-26MAY25NYKCLE-216")
    assert found is not None


def test_match_game_no_match_returns_none():
    games = [_state("LAL", "BOS")]
    found = match_game_for_kalshi(games, "KXNBATOTAL-26MAY25NYKCLE-216")
    assert found is None
