"""Unit tests for totals-market detection in MarketScanner."""

from __future__ import annotations

from src.markets.scanner import (
    DEFAULT_SERIES_TICKERS,
    QualifiedMarket,
    _classify_market_type,
    classify_sport,
)


def test_nba_totals_ticker_classified_as_totals():
    market_type, strike = _classify_market_type(
        {"ticker": "KXNBATOTAL-26MAY25NYKCLE-216"}
    )
    assert market_type == "totals"
    assert strike == 216.0


def test_nba_totals_three_digit_strike():
    market_type, strike = _classify_market_type(
        {"ticker": "KXNBATOTAL-26MAY25NYKCLE-225"}
    )
    assert market_type == "totals"
    assert strike == 225.0


def test_nba_totals_two_digit_strike():
    # Edge-case low totals (rare but possible in second-half buckets).
    market_type, strike = _classify_market_type(
        {"ticker": "KXNBATOTAL-26MAY25NYKCLE-95"}
    )
    assert market_type == "totals"
    assert strike == 95.0


def test_nba_moneyline_ticker_classified_as_moneyline():
    market_type, strike = _classify_market_type(
        {"ticker": "KXNBAGAME-26MAY25NYKCLE-NYK"}
    )
    assert market_type == "moneyline"
    assert strike is None


def test_atp_market_classified_as_moneyline():
    market_type, strike = _classify_market_type(
        {"ticker": "KXATPMATCH-26MAY25BUSRUB-RUB"}
    )
    assert market_type == "moneyline"
    assert strike is None


def test_nba_totals_qualifies_as_nba_sport():
    """Totals markets should still classify as NBA (existing regex covers KXNBA*)."""
    sport, reason = classify_sport(
        {
            "ticker": "KXNBATOTAL-26MAY25NYKCLE-216",
            "title": "Will the total points in Knicks vs Cavaliers be in [216, 219)?",
            "series_ticker": "KXNBATOTAL",
        }
    )
    assert sport == "nba"
    assert reason is None


def test_default_series_includes_totals():
    assert "KXNBATOTAL" in DEFAULT_SERIES_TICKERS["nba"]


def test_qualified_market_defaults():
    """Backwards compatibility: QualifiedMarket without market_type=moneyline."""
    qm = QualifiedMarket(
        ticker="KXNBAGAME-1",
        title="Game 1",
        event_ticker="EVT-1",
        series_ticker="KXNBAGAME",
        sport="nba",
        volume_dollars=1_000_000,
        yes_bid=0.4,
        yes_ask=0.5,
        last_price=0.45,
        status="active",
        raw={},
    )
    assert qm.market_type == "moneyline"
    assert qm.totals_strike is None
