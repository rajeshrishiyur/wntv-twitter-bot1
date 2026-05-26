"""Unit tests for NBA / ATP / IPL sport classification filters."""

from __future__ import annotations

from src.markets.scanner import MarketScanner, classify_sport, estimate_dollar_volume


def _market(ticker: str, title: str, series: str = "") -> dict:
    return {
        "ticker": ticker,
        "title": title,
        "series_ticker": series,
    }


def test_nba_series_ticker_qualifies():
    sport, reason = classify_sport(_market("KXNBA-24-LAL", "Lakers vs Celtics", "KXNBA"))
    assert sport == "nba"
    assert reason is None


def test_nba_keyword_qualifies():
    sport, reason = classify_sport(_market("GAME-1", "NBA: Lakers vs Celtics"))
    assert sport == "nba"
    assert reason is None


def test_wnba_excluded():
    sport, reason = classify_sport(_market("KXWNBA-1", "WNBA Finals Game 1", "KXWNBA"))
    assert sport is None
    assert reason is not None


def test_ncaa_excluded():
    sport, reason = classify_sport(_market("GAME-2", "NCAA Men's Basketball Championship"))
    assert sport is None
    assert reason == "not nba or atp or wta or ipl"


def test_college_nba_title_excluded():
    sport, reason = classify_sport(_market("GAME-3", "NBA College Showcase: Duke vs UNC"))
    assert sport is None
    assert "excluded" in (reason or "")


def test_atp_series_qualifies():
    sport, reason = classify_sport(
        _market("KXATPMATCH-1", "Djokovic vs Alcaraz", "KXATPMATCH")
    )
    assert sport == "atp"
    assert reason is None


def test_atp_game_series_qualifies():
    sport, reason = classify_sport(
        _market("KXATPGAME-26MAY25KOK-ATM", "Kokkinakis vs Atmane", "KXATPGAME")
    )
    assert sport == "atp"
    assert reason is None


def test_tennis_grand_slam_series_qualifies():
    sport, reason = classify_sport(
        _market(
            "KXTENNISGRANDSLAM-26FRENCH-KOK",
            "French Open R128: Kokkinakis vs Atmane",
            "KXTENNISGRANDSLAM",
        )
    )
    assert sport == "atp"
    assert reason is None


def test_wta_included():
    sport, reason = classify_sport(_market("KXWTAMATCH-1", "Swiatek vs Sabalenka", "KXWTAMATCH"))
    assert sport == "atp"  # We group WTA under ATP for now
    assert reason is None


def test_atp_doubles_series_excluded():
    sport, reason = classify_sport(
        _market("KXATPDOUBLES-1", "ATP Doubles QF", "KXATPDOUBLES")
    )
    assert sport is None
    assert "doubles" in (reason or "").lower() or "WTA" in (reason or "") or "excluded" in (reason or "")


def test_table_tennis_excluded():
    sport, reason = classify_sport(
        _market("KXTABLETENNIS-1", "Table Tennis Match", "KXTABLETENNIS")
    )
    assert sport is None


def test_tt_elite_excluded():
    sport, reason = classify_sport(
        _market("KXTTELITEGAME-1", "TT Elite Series", "KXTTELITEGAME")
    )
    assert sport is None


def test_tennis_exhibition_excluded():
    sport, reason = classify_sport(
        _market("KXTENNISEXHIBITION-1", "Exhibition match", "KXTENNISEXHIBITION")
    )
    assert sport is None


def test_battle_of_sexes_excluded():
    sport, reason = classify_sport(
        _market("KXBATTLEOFSEXES-1", "Battle of the Sexes", "KXBATTLEOFSEXES")
    )
    assert sport is None


def test_espy_tennis_excluded():
    """Entertainment-category 'best tennis player' futures must be skipped."""
    sport, reason = classify_sport(
        _market("KXESPYTENNIS-1", "BEST TENNIS PLAYER", "KXESPYTENNIS")
    )
    assert sport is None


def test_atp_doubles_excluded():
    sport, reason = classify_sport(
        _market("KXATPMATCH-2", "ATP Doubles Match: Team A vs Team B", "KXATPMATCH")
    )
    assert sport is None
    assert "doubles" in (reason or "").lower() or "excluded" in (reason or "")


def test_french_open_men_qualifies_by_series():
    sport, reason = classify_sport(
        _market(
            "KXFRENCHOPEN-26MAY25KOKKINAKIS-ATMANE",
            "Kokkinakis vs Atmane",
            "KXFRENCHOPEN",
        )
    )
    assert sport == "atp"
    assert reason is None


def test_french_open_keyword_qualifies():
    sport, reason = classify_sport(
        _market(
            "FOPEN-1",
            "French Open Men's Singles: Kokkinakis vs Atmane",
        )
    )
    assert sport == "atp"
    assert reason is None


def test_wimbledon_men_qualifies():
    sport, reason = classify_sport(
        _market(
            "KXWIMBLEDON-26JUL01-DJOKOVIC",
            "Djokovic — Wimbledon Men's Singles",
            "KXWIMBLEDON",
        )
    )
    assert sport == "atp"


def test_us_open_men_qualifies():
    sport, reason = classify_sport(
        _market("KXUSOPEN-1", "US Open Men's Singles Final", "KXUSOPEN")
    )
    assert sport == "atp"


def test_parlay_multi_leg_excluded():
    """KXMVE* / multi-leg / combo / cross-category markets are never traded."""
    sport, reason = classify_sport(
        _market(
            "KXMVESPORTSMULTIGAMEEXTENDED-S2026A645448633E-090B273AA5A",
            "yes Andrey Rublev, yes Tommy Paul, yes Thanasi Kokkinakis",
            "KXMVESPORTSMULTIGAMEEXTENDED",
        )
    )
    assert sport is None
    assert "parlay" in (reason or "").lower() or "combo" in (reason or "").lower()


def test_cross_category_parlay_excluded():
    sport, reason = classify_sport(
        _market(
            "KXMVECROSSCATEGORY-S2026CC9F688A95A-F8A69E8F826",
            "yes Buse, yes Kokkinakis, yes Udvardy",
            "KXMVECROSSCATEGORY",
        )
    )
    assert sport is None
    assert "parlay" in (reason or "").lower() or "combo" in (reason or "").lower()


def test_grand_slam_womens_included():
    sport, reason = classify_sport(
        _market(
            "KXFRENCHOPEN-26MAY25-SWIATEK",
            "French Open Women's Singles: Swiatek vs Sabalenka",
            "KXFRENCHOPEN",
        )
    )
    assert sport == "atp"
    assert reason is None


def test_unrelated_sport_rejected():
    sport, reason = classify_sport(_market("KXNFL-1", "NFL Super Bowl Winner"))
    assert sport is None
    assert reason == "not nba or atp or wta or ipl"


def test_ipl_series_ticker_qualifies():
    sport, reason = classify_sport(
        _market("KXIPLGAME-26APR04MIDCD", "Delhi Capitals vs Mumbai Indians", "KXIPLGAME")
    )
    assert sport == "ipl"
    assert reason is None


def test_ipl_keyword_qualifies():
    sport, reason = classify_sport(
        _market("GAME-IPL-1", "IPL: Royal Challengers vs Chennai Super Kings")
    )
    assert sport == "ipl"
    assert reason is None


def test_wpl_excluded():
    sport, reason = classify_sport(
        _market("KXWPL-1", "WPL Final: Mumbai Indians vs Delhi Capitals", "KXWPL")
    )
    assert sport is None
    assert reason is not None


def test_volume_filter_excludes_low_volume_market():
    class FakeClient:
        pass

    scanner = MarketScanner(FakeClient(), ["nba"], min_volume_dollars=500_000)
    low = {
        "ticker": "KXNBAGAME-1",
        "title": "Game 1",
        "status": "open",
        "volume_fp": "100000",
        "last_price_dollars": "0.50",
        "yes_bid_dollars": "0.48",
        "yes_ask_dollars": "0.52",
    }
    high = dict(low)
    high["ticker"] = "KXNBAGAME-2"
    high["volume_fp"] = "2000000"

    # New formula: raw contracts (Kalshi $1-face-value notional)
    assert estimate_dollar_volume(low) == 100_000
    assert estimate_dollar_volume(high) == 2_000_000
    assert scanner._qualify_market(low, sport_hint="nba") is None
    assert scanner._qualify_market(high, sport_hint="nba") is not None


def test_scan_combines_event_volume_across_tickers():
    """Both sides of Buse vs Rublev should pass a 1M filter when their event
    volumes sum to ~2M, even though each ticker individually is below 1M."""

    class FakeClient:
        def __init__(self):
            self.calls = 0

        def get_markets(self, **kwargs):
            self.calls += 1
            series = kwargs.get("series_ticker")
            if series != "KXATPMATCH" or self.calls > 1:
                return {"markets": []}
            return {"markets": [
                {
                    "ticker": "KXATPMATCH-BUSRUB-BUS",
                    "event_ticker": "KXATPMATCH-BUSRUB",
                    "series_ticker": series,
                    "status": "active",
                    "volume_fp": "987000",
                    "yes_bid_dollars": "0.27",
                    "yes_ask_dollars": "0.28",
                    "title": "Will Buse win",
                    "yes_sub_title": "Ignacio Buse",
                },
                {
                    "ticker": "KXATPMATCH-BUSRUB-RUB",
                    "event_ticker": "KXATPMATCH-BUSRUB",
                    "series_ticker": series,
                    "status": "active",
                    "volume_fp": "950000",
                    "yes_bid_dollars": "0.72",
                    "yes_ask_dollars": "0.73",
                    "title": "Will Rublev win",
                    "yes_sub_title": "Andrey Rublev",
                },
                {
                    "ticker": "KXATPMATCH-SMALL-SMA",
                    "event_ticker": "KXATPMATCH-SMALL",
                    "series_ticker": series,
                    "status": "active",
                    "volume_fp": "50000",
                    "yes_bid_dollars": "0.45",
                    "yes_ask_dollars": "0.46",
                    "title": "Will Player A win",
                    "yes_sub_title": "Player A",
                },
            ]}

    scanner = MarketScanner(
        FakeClient(),
        ["atp"],
        min_volume_dollars=1_000_000,
        series_tickers={"atp": ["KXATPMATCH"]},
        max_pages_per_series=1,
    )
    result = scanner.scan(limit=10)
    tickers = sorted(m.ticker for m in result)
    assert tickers == ["KXATPMATCH-BUSRUB-BUS", "KXATPMATCH-BUSRUB-RUB"]
    for m in result:
        assert m.volume_dollars == 987_000 + 950_000


def test_underdog_ticker_volume_not_shrunk_by_low_price():
    """Buse vs Rublev (real Kalshi data) — underdog at 28¢ should still pass
    the 500K filter when raw contract volume is ~1M."""
    underdog = {
        "ticker": "KXATPMATCH-26MAY24BUSRUB-BUS",
        "volume_fp": "987173.21",
        "volume_24h_fp": "953210.15",
        "last_price_dollars": "0.28",
        "yes_bid_dollars": "0.27",
        "yes_ask_dollars": "0.28",
    }
    favorite = dict(underdog)
    favorite["ticker"] = "KXATPMATCH-26MAY24BUSRUB-RUB"
    favorite["last_price_dollars"] = "0.72"
    favorite["yes_bid_dollars"] = "0.72"
    favorite["yes_ask_dollars"] = "0.73"

    # Both sides have same contract flow → same notional volume.
    assert estimate_dollar_volume(underdog) == estimate_dollar_volume(favorite)
    assert estimate_dollar_volume(underdog) >= 500_000
