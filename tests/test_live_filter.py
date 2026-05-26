"""Tests for live-game detection via classify_live_state.

Field names mirror what Kalshi prod actually returns: snake_case _date /
_datetime suffixes, and event_occurrence_datetime as the canonical game-start.
"""

from __future__ import annotations

import time

from src.markets.scanner import classify_live_state


def test_live_game_in_progress():
    now = time.time()
    market = {
        "open_date": now - 60 * 60,
        "close_date": now + 2 * 60 * 60,
        "event_occurrence_datetime": now - 30 * 60,  # match started 30 min ago
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "live"


def test_pregame_market():
    now = time.time()
    market = {
        "open_date": now + 30 * 60,
        "close_date": now + 4 * 60 * 60,
        "event_occurrence_datetime": now + 60 * 60,  # game in 1 hr
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "pregame"


def test_post_game_market_by_status():
    now = time.time()
    market = {
        "event_occurrence_datetime": now - 4 * 60 * 60,
        "status": "settled",
    }
    assert classify_live_state(market, now=now) == "post"


def test_futures_market_long_window():
    """Championship futures: event_occurrence weeks away."""
    now = time.time()
    market = {
        "open_date": now - 30 * 24 * 3600,
        "close_date": now + 60 * 24 * 3600,
        "event_occurrence_datetime": now + 60 * 24 * 3600,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "futures"


def test_futures_event_a_week_away():
    now = time.time()
    market = {
        "event_occurrence_datetime": now + 7 * 24 * 3600,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "futures"


def test_nba_game_market_opened_early_is_pregame():
    """NBA game markets open 1-2 days before tipoff. For NBA,
    event_occurrence_datetime is the determination time (~3h after tipoff).
    With determination 9 hours out (tipoff in ~6 hrs), the bot should treat
    the market as PREGAME."""
    now = time.time()
    market = {
        "ticker": "KXNBAGAME-26MAY25NYKCLE-NYK",
        "series_ticker": "KXNBAGAME",
        "open_date": now - 36 * 3600,
        # close_date is the settlement deadline (10 days later), NOT game end
        "close_date": now + 10 * 24 * 3600,
        # determination ~9 hrs out → inferred tipoff ~6 hrs out
        "event_occurrence_datetime": now + 9 * 3600,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "pregame"


def test_nba_game_in_progress_is_live():
    """For NBA, event_occurrence_datetime is the determination time
    (~3h after tipoff). Once tipoff has passed and status is active, the game
    is live and tradeable — even though event_occurrence_datetime is still in
    the future."""
    now = time.time()
    market = {
        "ticker": "KXNBAGAME-26MAY25NYKCLE-NYK",
        "series_ticker": "KXNBAGAME",
        "open_date": now - 36 * 3600,
        "close_date": now + 10 * 24 * 3600,
        # determination ~2.5 hrs out → inferred tipoff 30 min ago
        "event_occurrence_datetime": now + 2.5 * 3600,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "live"


def test_nba_knicks_cavs_halftime_regression():
    """Regression for Game 4 KXNBAGAME-26MAY25NYKCLE.
    At ~01:31 UTC on May 26 the game was at halftime (live), but
    event_occurrence_datetime was 03:00 UTC May 26 — i.e. ~1.5 hours in the
    future. Old logic flagged this as pregame and the bot skipped the market.
    New NBA-aware logic infers tipoff = event_occurrence - 3h, so tipoff was
    ~1.5 hours ago → market should be classified as live."""
    now = 1779759061.0  # 2026-05-26T01:31:01Z
    event_occurrence = 1779764400.0  # 2026-05-26T03:00:00Z
    market = {
        "ticker": "KXNBAGAME-26MAY25NYKCLE-NYK",
        "series_ticker": "KXNBAGAME",
        "event_ticker": "KXNBAGAME-26MAY25NYKCLE",
        "event_occurrence_datetime": event_occurrence,
        "open_date": now - 7 * 24 * 3600,
        "close_date": event_occurrence + 14 * 24 * 3600,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "live"


def test_nba_game_two_days_out_still_futures():
    """An NBA game with determination time > 48h away is futures even after
    the -3h NBA tipoff adjustment, so we don't accidentally treat it as
    pregame."""
    now = time.time()
    market = {
        "ticker": "KXNBAGAME-26JUN10MIATBOS-BOS",
        "series_ticker": "KXNBAGAME",
        "event_occurrence_datetime": now + 60 * 3600,  # 60h ahead
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "futures"


def test_atp_tennis_event_occurrence_is_actual_start():
    """Sanity: ATP tennis markets must NOT use the NBA -3h adjustment.
    event_occurrence_datetime 30 min in the future = pregame for tennis
    (match hasn't started)."""
    now = time.time()
    market = {
        "ticker": "KXATPMATCH-26MAY26ALCSIN-ALC",
        "series_ticker": "KXATPMATCH",
        "event_occurrence_datetime": now + 30 * 60,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "pregame"


def test_tennis_long_match_still_live_after_start_date():
    """Regression: Kokkinakis vs Atmane started May 24 12:00 UTC but is still
    live at May 25 (5-set match continued the next day). event_occurrence is
    ~27 hours ago but status=active means still in progress."""
    now = time.time()
    market = {
        "open_date": now - 4 * 24 * 3600,
        "close_date": now + 13 * 24 * 3600,
        "event_occurrence_datetime": now - 27 * 3600,
        "expected_expiration_date": now - 27 * 3600,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "live"


def test_tennis_long_match_settled_is_post():
    """Same shape as above but status=settled => post."""
    now = time.time()
    market = {
        "event_occurrence_datetime": now - 27 * 3600,
        "status": "settled",
    }
    assert classify_live_state(market, now=now) == "post"


def test_unknown_when_no_times():
    now = time.time()
    market: dict = {"status": "active"}
    # No timing data: fall back to "live" to avoid over-filtering.
    assert classify_live_state(market, now=now) == "live"


def test_iso_string_timestamps_parsed():
    """Kalshi returns ISO-8601 strings like '2026-05-24T12:00:00Z'."""
    from datetime import datetime, timedelta, timezone
    now = time.time()
    soon = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    earlier = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    market = {
        "open_date": earlier,
        "close_date": soon,
        "event_occurrence_datetime": earlier,
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "live"


def test_alternate_camel_case_keys_pregame():
    """camelCase variants are parsed and event_t in future → pregame."""
    now = time.time()
    market = {
        "openTime": now - 3600,
        "closeTime": now + 10 * 24 * 3600,
        "eventOccurrenceDatetime": now + 30 * 60,  # starts in 30 min
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "pregame"


def test_alternate_camel_case_keys_live():
    """camelCase variants with event_t in past + active → live."""
    now = time.time()
    market = {
        "openTime": now - 3600,
        "closeTime": now + 10 * 24 * 3600,
        "eventOccurrenceDatetime": now - 30 * 60,  # tipped off 30 min ago
        "status": "active",
    }
    assert classify_live_state(market, now=now) == "live"
