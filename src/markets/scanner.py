"""Market scanner for basketball + tennis (+ optional broad fallback)."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from src.kalshi.client import KalshiClient

logger = logging.getLogger(__name__)

# Series ticker prefixes (Kalshi naming)
NBA_SERIES = re.compile(r"^KX(NBA|NBAGAME)", re.I)
# NBA totals over/under markets, e.g. KXNBATOTAL-26MAY25NYKCLE-216
NBA_TOTALS_TICKER = re.compile(r"^KXNBATOTAL", re.I)
NBA_TOTALS_STRIKE = re.compile(r"-(\d{2,3})$")
# Men's and Women's tennis singles ONLY. Doubles, table tennis, exhibition,
# entertainment/futures, and mixed series are excluded explicitly below.
ATP_SERIES = re.compile(
    r"^KX("
    r"ATPMATCH|ATPGAME|ATPTOUR|ATPSINGLES|ATP\d|ATP$|"
    r"TENNISGRANDSLAM|"
    r"FRENCH(OPEN)?|FROPEN|FOPEN|ROLAND(GARROS)?|"
    r"WIMB(LEDON)?|"
    r"USO(PEN)?|"
    r"AUSO(PEN)?|AUSTRALIANOPEN|"
    r"GRANDSLAM|"
    r"DDFMENSINGLES"
    r")",
    re.I,
)
WTA_SERIES = re.compile(
    r"^KX("
    r"WTAMATCH|WTAGAME|WTATOUR|WTASINGLES|WTA\d|WTA$|"
    r"DDFWOMENSINGLES"
    r")",
    re.I,
)
# Series prefixes that MUST be rejected even if they contain "ATP" / "TENNIS"
ATP_REJECT_SERIES = re.compile(
    r"^KX("
    r"ATPDOUBLES|WTADOUBLES|"
    r"TABLETENNIS|TTELITE|ITTF|"
    r"EXHIBITION|TENNISEXHIBITION|BATTLEOFSEXES|"
    r"ESPYTENNIS|GOLFTENNISMAJORS|TENNISMAJOR|SINNERFINISH"
    r")",
    re.I,
)
IPL_SERIES = re.compile(r"^KXIPL", re.I)

# Title/text exclusions
EXCLUDE_NBA = re.compile(
    r"\b(wnba|ncaa|college|march\s*madness|g\s*[- ]?league|gleague|euroleague|"
    r"euro\s*league|nbl|cba|fib|women|woman|ladies)\b",
    re.I,
)
EXCLUDE_ATP = re.compile(
    r"\b(doubles|double\s+match|"
    r"junior|juniors|wheelchair)\b",
    re.I,
)
EXCLUDE_IPL = re.compile(
    r"\b(wpl|women|woman|ladies|big\s+bash|bbl|pakistan\s+super|psl|"
    r"caribbean\s+premier|cpl|international|test\s+match)\b",
    re.I,
)

NBA_KEYWORDS = re.compile(r"\bnba\b", re.I)
ATP_KEYWORDS = re.compile(
    r"\b(atp|wta|itf|challenger|m15|m25|m50|w15|w25|w50|"
    r"atp\s+tour|wta\s+tour|atp\s+match|wta\s+match|"
    r"tennis|"
    r"french\s+open|roland\s+garros|"
    r"wimbledon|us\s+open|australian\s+open|"
    r"grand\s+slam|"
    r"men'?s?\s+singles|women'?s?\s+singles|men'?s?\s+tennis|women'?s?\s+tennis)\b",
    re.I,
)

IPL_KEYWORDS = re.compile(r"\b(ipl|indian\s+premier\s+league)\b", re.I)

ALLOWED_SPORTS = ("nba", "ncaab", "wnba", "atp", "wta")

# Hard-exclude Kalshi multi-leg / parlay / cross-category combo markets.
# These series let you bundle multiple "yes <player>" legs into one ticket,
# which violates the bot's single-leg trading rule.
PARLAY_SERIES = re.compile(
    r"^KX(MVE|MULTI|PARLAY|COMBO|CROSSCATEGORY|MULTIGAME|MULTILEG)",
    re.I,
)
PARLAY_TICKER = re.compile(
    r"^KX(MVE|MULTI|PARLAY|COMBO|CROSSCATEGORY|MULTIGAME|MULTILEG)",
    re.I,
)


# Market type taxonomy. The bot dispatches to a strategy based on market_type:
#   - "moneyline": who wins (KXNBAGAME, KXATPMATCH, KXIPLGAME) -> System1Engine
#   - "totals":    over/under or bucketed totals (KXNBATOTAL, future cricket runs) -> System2TotalsEngine
#   - "spread":    point spreads (not yet implemented)
#   - "other":     anything else, falls through to System1 for backwards compatibility
MARKET_TYPES = ("moneyline", "totals", "spread", "other")


def _classify_market_type(market: dict[str, Any]) -> tuple[str, Optional[float]]:
    """Detect market_type and (when applicable) the totals strike.

    Returns ("totals", 216.0) for a Kalshi NBA totals ticker like
    KXNBATOTAL-26MAY25NYKCLE-216, otherwise ("moneyline", None).

    The trailing integer in the ticker is the strike in points (Kalshi totals
    markets are bucketed with adjacent strikes a fixed number of points apart;
    the bucket bounds are resolved later from the strike ladder).
    """
    ticker = str(market.get("ticker") or "")
    if NBA_TOTALS_TICKER.match(ticker):
        m = NBA_TOTALS_STRIKE.search(ticker)
        if m:
            try:
                return "totals", float(m.group(1))
            except ValueError:
                return "totals", None
        return "totals", None
    return "moneyline", None


@dataclass
class QualifiedMarket:
    ticker: str
    title: str
    event_ticker: str
    series_ticker: str
    sport: str
    volume_dollars: float
    yes_bid: float
    yes_ask: float
    last_price: float
    status: str
    raw: dict[str, Any]
    live_state: str = "unknown"  # "live" | "pregame" | "post" | "futures" | "unknown"
    market_type: str = "moneyline"  # see MARKET_TYPES
    totals_strike: Optional[float] = None  # set when market_type == "totals"


def _parse_timestamp(value: Any) -> Optional[float]:
    """Parse Kalshi ISO-8601 time string or epoch number to unix seconds."""
    if value in (None, "", 0):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    # Kalshi often returns "2026-05-25T19:30:00Z"
    try:
        from datetime import datetime, timezone
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).astimezone(timezone.utc).timestamp()
    except Exception:
        return None


def _first_timestamp(market: dict[str, Any], keys: tuple[str, ...]) -> Optional[float]:
    """Return the first parseable timestamp from any of the candidate keys."""
    for k in keys:
        if k in market:
            t = _parse_timestamp(market.get(k))
            if t:
                return t
    return None


# Kalshi field-name variants for each timing concept.
# Real responses we've seen on prod use snake_case _date / _datetime / _time suffixes.
OPEN_TIME_KEYS = ("open_time", "openTime", "open_date", "openDate")
CLOSE_TIME_KEYS = ("close_time", "closeTime", "close_date", "closeDate")
EVENT_TIME_KEYS = (
    "event_occurrence_datetime",
    "event_occurrence_date",
    "event_occurrence_time",
    "eventOccurrenceDatetime",
    "expected_expiration_time",
    "expected_expiration_date",
    "expected_expiration_datetime",
    "expectedExpirationTime",
    "target_datetime",
)
SETTLED_STATUSES = ("settled", "finalized", "resolved", "closed", "expired")

# NBA-specific: Kalshi sets `event_occurrence_datetime` to the expected
# *determination* time (≈ end of game), NOT tipoff. NBA games run ~2.5 hours;
# rounded to 3.0 to match observed Kalshi data (e.g. KXNBAGAME-26MAY25NYKCLE
# had event_occurrence_datetime exactly 3h after the milestone start_date).
# Subtract this offset from event_occurrence_datetime to estimate tipoff.
NBA_GAME_DURATION_HOURS = 3.0


def _is_nba_market(market: dict[str, Any]) -> bool:
    """Detect NBA markets by series_ticker / ticker prefix."""
    series = str(market.get("series_ticker") or "").upper()
    ticker = str(market.get("ticker") or "").upper()
    if NBA_SERIES.match(series):
        return True
    if NBA_SERIES.match(ticker):
        return True
    return False


def classify_live_state(
    market: dict[str, Any],
    now: Optional[float] = None,
    live_window_hours: float = 12.0,
    futures_threshold_hours: float = 48.0,
) -> str:
    """
    Return one of: "live", "pregame", "post", "futures", "unknown".

    Kalshi sports markets expose several timing fields. The most useful is
    `event_occurrence_datetime`. For tennis and cricket this is the actual
    match/game start time. For NBA, however, Kalshi sets it to the expected
    *determination* time (~3 hours after tipoff), so we subtract
    NBA_GAME_DURATION_HOURS to estimate the real tipoff. The `close_*` field
    is often the SETTLEMENT deadline (days or weeks after game end) so it
    cannot be used alone to detect futures.

    Heuristic, in priority order:
    1. status in (settled/finalized/...)                 -> "post"
    2. event_start exists (NBA: tipoff = event_occurrence - 3h; others:
       event_occurrence directly):
        - raw event_occurrence delta > futures_threshold_hours -> "futures"
          (uses raw value so an NBA game scheduled 2 days out still resolves
          to futures rather than pregame)
        - tipoff delta > 0  (any future start time)      -> "pregame"
        - tipoff delta < -live_window_hours AND status=='active' -> "live"
          (long match in progress, e.g. tennis 5-setter spanning days)
        - tipoff delta < -live_window_hours              -> "post"
        - status == 'active'                             -> "live"
        - otherwise                                      -> "post"
    3. No event_start:
        - open_time in future                            -> "pregame"
        - close_time in the past                         -> "post"
        - default                                        -> "live"
    """
    import time as _t
    now = now if now is not None else _t.time()

    open_t = _first_timestamp(market, OPEN_TIME_KEYS)
    close_t = _first_timestamp(market, CLOSE_TIME_KEYS)
    event_t = _first_timestamp(market, EVENT_TIME_KEYS)
    status = (str(market.get("status") or "")).strip().lower()

    if status in SETTLED_STATUSES:
        return "post"

    if event_t is not None:
        # For NBA, infer tipoff time from the determination time. For other
        # sports (tennis, cricket), event_t already represents the actual
        # start time so we leave it untouched.
        if _is_nba_market(market):
            tipoff_t = event_t - NBA_GAME_DURATION_HOURS * 3600
        else:
            tipoff_t = event_t

        # Futures uses raw event_t so a determination time 50h out still
        # qualifies as futures, even after the NBA -3h adjustment.
        if (event_t - now) > futures_threshold_hours * 3600:
            return "futures"

        delta = tipoff_t - now
        if delta > 0:
            return "pregame"
        # delta <= 0: tipoff has passed
        if delta < -live_window_hours * 3600:
            # Long past start — only "live" if status is still active
            # (multi-day match, paused game, etc.). Otherwise treat as post.
            return "live" if status == "active" else "post"
        if status == "active":
            return "live"
        return "post"

    # No event_start — fall back to open/close heuristics.
    if open_t is not None and open_t > now:
        return "pregame"
    if close_t is not None and close_t < now:
        return "post"
    return "live"


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def estimate_dollar_volume(market: dict[str, Any]) -> float:
    """
    Estimate dollar volume for filtering/display.

    Kalshi contracts have $1 face-value max payout, so the number of traded
    contracts is the right notional measure. Multiplying by price would
    under-count underdog tickers (Buse at 28¢ with 987K contracts is just as
    liquid as Rublev at 72¢ with the same contract flow).

    Prefer Kalshi's liquidity_dollars when present, otherwise fall back to
    max(volume_24h_fp, volume_fp) — both are contract counts.
    """
    liquidity = _parse_float(market.get("liquidity_dollars"))
    if liquidity > 0:
        return liquidity

    volume_fp = _parse_float(market.get("volume_fp"))
    volume_24h = _parse_float(market.get("volume_24h_fp"))
    return max(volume_fp, volume_24h)


def _market_text(market: dict[str, Any], event: Optional[dict[str, Any]] = None) -> str:
    parts = [
        market.get("ticker", ""),
        market.get("title", ""),
        market.get("yes_sub_title", ""),
        market.get("no_sub_title", ""),
        market.get("event_ticker", ""),
        market.get("series_ticker", ""),
    ]
    if event:
        parts.extend(
            [
                event.get("title", ""),
                event.get("category", ""),
                event.get("series_ticker", ""),
                " ".join(event.get("tags") or []),
            ]
        )
    return " ".join(str(p) for p in parts if p)


def classify_sport(
    market: dict[str, Any],
    event: Optional[dict[str, Any]] = None,
    allowed_sports: Optional[list[str]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """
    Return (sport, reject_reason). sport is 'nba', 'atp', or 'ipl' if qualified.
    """
    allowed = [s.lower() for s in (allowed_sports or ALLOWED_SPORTS)]
    unsupported_reason = f"not {' or '.join(allowed)}"
    text = _market_text(market, event)
    ticker = market.get("ticker", "")
    series = (market.get("series_ticker") or (event.get("series_ticker") if event else "") or "").upper()

    # Always reject multi-leg / parlay / cross-category combo markets.
    if PARLAY_SERIES.match(series) or PARLAY_TICKER.match(ticker.upper()):
        return None, "excluded: multi-leg / parlay / combo market"

    # Always reject WTA / table tennis / doubles / exhibition / entertainment-futures series.
    if ATP_REJECT_SERIES.match(series) or ATP_REJECT_SERIES.match(ticker.upper()):
        return None, "excluded: WTA / doubles / table tennis / exhibition / futures"

    candidates: list[tuple[str, str]] = []

    if "nba" in allowed or "ncaab" in allowed or "wnba" in allowed:
        if NBA_SERIES.match(series) or NBA_SERIES.search(ticker.upper()):
            candidates.append(("nba", "series/ticker match"))
        elif "KXNCAAB" in ticker.upper() or "KXNCAAB" in series:
            candidates.append(("ncaab", "series/ticker match"))
        elif "KXWNBA" in ticker.upper() or "KXWNBA" in series:
            candidates.append(("wnba", "series/ticker match"))
        elif NBA_KEYWORDS.search(text):
            candidates.append(("nba", "keyword match"))

    if "atp" in allowed or "wta" in allowed:
        if WTA_SERIES.match(series) or WTA_SERIES.search(ticker.upper()):
            candidates.append(("wta", "series/ticker match"))
        elif ATP_SERIES.match(series) or ATP_SERIES.search(ticker.upper()):
            candidates.append(("atp", "series/ticker match"))
        elif ATP_KEYWORDS.search(text):
            candidates.append(("atp", "keyword match"))

    if "ipl" in allowed:
        if IPL_SERIES.match(series) or IPL_SERIES.search(ticker.upper()):
            candidates.append(("ipl", "series/ticker match"))
        elif IPL_KEYWORDS.search(text):
            candidates.append(("ipl", "keyword match"))

    if not candidates:
        return None, unsupported_reason

    # Prefer series/ticker matches over keyword matches
    for sport, reason in candidates:
        if EXCLUDE_NBA.search(text) and sport == "nba":
            logger.debug(
                "Filtered %s: excluded non-NBA basketball (%s)",
                ticker or text[:60],
                reason,
            )
            continue
        if EXCLUDE_ATP.search(text) and sport == "atp":
            logger.debug(
                "Filtered %s: excluded non-ATP tennis (%s)",
                ticker or text[:60],
                reason,
            )
            continue
        if EXCLUDE_IPL.search(text) and sport == "ipl":
            logger.debug(
                "Filtered %s: excluded non-IPL cricket (%s)",
                ticker or text[:60],
                reason,
            )
            continue
        logger.debug("Qualified %s as %s (%s)", ticker, sport, reason)
        return sport, None

    # All candidates excluded
    if any(s == "nba" for s, _ in candidates):
        return None, "excluded: wnba/ncaa/college/other basketball"
    if any(s == "ipl" for s, _ in candidates):
        return None, "excluded: wpl/other cricket leagues"
    return None, "excluded: challenger/doubles"


def resolve_event_ticker(market_ticker: str, stored_event: str = "") -> str:
    """Resolve Kalshi event_ticker for a market ticker (one match / game).

    Moneyline tickers end with a team or player suffix, e.g.
    ``KXATPMATCH-26MAY25AUGALT-ALT`` -> event ``KXATPMATCH-26MAY25AUGALT``.
    Prefer the value cached from the API when available.
    """
    if stored_event:
        return stored_event
    parts = market_ticker.rsplit("-", 1)
    if len(parts) == 2 and parts[1].isalpha() and len(parts[1]) <= 6:
        return parts[0]
    return market_ticker


def infer_sport_from_ticker(ticker: str) -> str:
    """Infer sport label from Kalshi ticker/series prefix."""
    upper = ticker.upper()
    if NBA_SERIES.search(upper):
        return "nba"
    if WTA_SERIES.search(upper):
        return "wta"
    if ATP_SERIES.search(upper):
        return "atp"
    if IPL_SERIES.search(upper):
        return "ipl"
    return "unknown"


def detect_sport(text: str, allowed_sports: list[str]) -> Optional[str]:
    """Legacy helper — classify from free text only."""
    sport, _ = classify_sport({"title": text, "ticker": text}, allowed_sports=allowed_sports)
    return sport


DEFAULT_SERIES_TICKERS = {
    "nba": ["KXNBA", "KXNBAGAME", "KXNBATOTAL"],
    "atp": [
        "KXATPMATCH",
        "KXATPGAME",
        "KXATPTOUR",
        "KXTENNISGRANDSLAM",
        "KXDDFMENSINGLES",
    ],
    "wta": [
        "KXWTAMATCH",
        "KXWTAGAME",
        "KXWTATOUR",
        "KXDDFWOMENSINGLES",
    ],
    "ipl": ["KXIPL", "KXIPLGAME"],
}


class MarketScanner:
    """Find open NBA / ATP / IPL markets above volume threshold."""

    def __init__(
        self,
        client: KalshiClient,
        allowed_sports: list[str],
        min_volume_dollars: float = 2_000_000,
        status: str = "open",
        *,
        series_tickers: Optional[dict[str, list[str]]] = None,
        max_pages_per_series: int = 5,
        page_size: int = 50,
        page_delay_seconds: float = 0.6,
        live_only: bool = False,
        live_window_hours: float = 8.0,
        include_all_sports_scan: bool = False,
        max_global_scan_pages: int = 6,
    ):
        self.client = client
        self.allowed_sports = [s.lower() for s in allowed_sports]
        self.min_volume_dollars = float(min_volume_dollars)
        self.status = status
        self.series_tickers = series_tickers or DEFAULT_SERIES_TICKERS
        self.max_pages_per_series = max_pages_per_series
        self.page_size = page_size
        self.page_delay_seconds = page_delay_seconds
        self.live_only = live_only
        self.live_window_hours = float(live_window_hours)
        self.include_all_sports_scan = bool(include_all_sports_scan)
        self.max_global_scan_pages = int(max_global_scan_pages)
        self._filter_stats: dict[str, int] = {
            "sport": 0, "volume": 0, "status": 0, "live": 0,
        }

    def scan(self, limit: int = 200) -> list[QualifiedMarket]:
        """Scan markets in two passes so volume filter uses combined EVENT volume.

        Phase 1: collect all qualifying markets (sport + status + live filters) with
                 NO volume threshold — gives us every ticker in each event.
        Phase 2: sum volume across all tickers sharing the same event_ticker.
        Phase 3: keep tickers whose EVENT total clears self.min_volume_dollars.
                 The displayed volume on each ticker is the event total so the UI
                 shows the same "combined" number you see on Kalshi's website.
        """
        saved_min = self.min_volume_dollars
        self.min_volume_dollars = 0.0
        seen: set[str] = set()
        initial: list[QualifiedMarket] = []
        self._filter_stats = {"sport": 0, "volume": 0, "status": 0, "live": 0}
        try:
            for sport in self.allowed_sports:
                for series in self.series_tickers.get(sport, []):
                    for qm in self._scan_series(series, sport, 9999):
                        if qm.ticker in seen:
                            continue
                        seen.add(qm.ticker)
                        initial.append(qm)
            # Optional broad fallback: scan all open markets then classify by text/ticker.
            # This catches tennis/basketball series not explicitly listed in config.
            if self.include_all_sports_scan or not initial:
                for qm in self._scan_global(remaining=2000):
                    if qm.ticker in seen:
                        continue
                    seen.add(qm.ticker)
                    initial.append(qm)
        finally:
            self.min_volume_dollars = saved_min

        event_volume: dict[str, float] = {}
        for qm in initial:
            ev = qm.event_ticker or qm.ticker
            event_volume[ev] = event_volume.get(ev, 0.0) + qm.volume_dollars

        qualified: list[QualifiedMarket] = []
        filtered_by_volume = 0
        for qm in initial:
            ev = qm.event_ticker or qm.ticker
            ev_vol = event_volume.get(ev, qm.volume_dollars)
            if ev_vol < self.min_volume_dollars:
                filtered_by_volume += 1
                continue
            qm.volume_dollars = ev_vol  # display combined event volume on each ticker
            qualified.append(qm)
        self._filter_stats["volume"] = filtered_by_volume

        qualified.sort(key=lambda m: m.volume_dollars, reverse=True)
        logger.info(
            "Found %d qualifying markets (event volume >= $%.0f) — "
            "filtered: sport=%d volume=%d",
            len(qualified),
            self.min_volume_dollars,
            self._filter_stats["sport"],
            self._filter_stats["volume"],
        )
        return qualified[:limit]

    def _scan_global(self, remaining: int) -> list[QualifiedMarket]:
        results: list[QualifiedMarket] = []
        cursor: Optional[str] = None
        for _ in range(max(1, self.max_global_scan_pages)):
            if remaining <= 0:
                break
            try:
                resp = self.client.get_markets(
                    status=self.status,
                    limit=min(self.page_size, remaining, 200),
                    cursor=cursor,
                )
            except Exception as exc:
                logger.warning("Global scan failed: %s", exc)
                break
            markets = resp.get("markets", [])
            if not markets:
                break
            for market in markets:
                qm = self._qualify_market(market, sport_hint=None)
                if qm:
                    results.append(qm)
                    remaining -= 1
                    if remaining <= 0:
                        break
            cursor = resp.get("cursor")
            if not cursor:
                break
            if self.page_delay_seconds > 0:
                time.sleep(self.page_delay_seconds)
        return results

    def _scan_series(self, series_ticker: str, sport: str, remaining: int) -> list[QualifiedMarket]:
        results: list[QualifiedMarket] = []
        cursor: Optional[str] = None

        for _ in range(self.max_pages_per_series):
            if remaining <= 0:
                break
            try:
                resp = self.client.get_markets(
                    status=self.status,
                    series_ticker=series_ticker,
                    limit=min(self.page_size, remaining, 200),
                    cursor=cursor,
                )
            except Exception as exc:
                logger.warning("Series scan failed for %s: %s", series_ticker, exc)
                break

            markets = resp.get("markets", [])
            if not markets:
                logger.debug("No markets returned for series %s", series_ticker)
                break

            for market in markets:
                market["series_ticker"] = market.get("series_ticker") or series_ticker
                qm = self._qualify_market(market, sport_hint=sport)
                if qm:
                    results.append(qm)
                    remaining -= 1
                    if remaining <= 0:
                        break

            cursor = resp.get("cursor")
            if not cursor:
                break
            if self.page_delay_seconds > 0:
                time.sleep(self.page_delay_seconds)

        return results

    def _qualify_market(
        self,
        market: dict[str, Any],
        event: Optional[dict[str, Any]] = None,
        sport_hint: Optional[str] = None,
    ) -> Optional[QualifiedMarket]:
        ticker = market.get("ticker", "")

        if market.get("status") not in (self.status, "active", "open", None):
            if self.status == "open" and market.get("status") != "active":
                self._filter_stats["status"] = self._filter_stats.get("status", 0) + 1
                return None

        sport = sport_hint
        reject_reason = None
        if not sport:
            sport, reject_reason = classify_sport(market, event, self.allowed_sports)
        if not sport:
            self._filter_stats["sport"] += 1
            unsupported = f"not {' or '.join(self.allowed_sports)}"
            if reject_reason and reject_reason != unsupported:
                logger.info("Sport filter: %s — %s", ticker, reject_reason)
            return None

        volume_dollars = estimate_dollar_volume(market)
        if volume_dollars < self.min_volume_dollars:
            self._filter_stats["volume"] += 1
            return None

        live_state = classify_live_state(market, live_window_hours=self.live_window_hours)
        if self.live_only and live_state in ("pregame", "post", "futures"):
            self._filter_stats["live"] = self._filter_stats.get("live", 0) + 1
            return None

        yes_bid = _parse_float(market.get("yes_bid_dollars"))
        yes_ask = _parse_float(market.get("yes_ask_dollars"))
        last = _parse_float(market.get("last_price_dollars"))

        title = market.get("title") or market.get("yes_sub_title") or ticker
        market_type, totals_strike = _classify_market_type(market)
        return QualifiedMarket(
            ticker=ticker,
            title=title,
            event_ticker=market.get("event_ticker", ""),
            series_ticker=market.get("series_ticker", event.get("series_ticker", "") if event else ""),
            sport=sport,
            volume_dollars=volume_dollars,
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            last_price=last or (yes_bid + yes_ask) / 2,
            status=market.get("status", ""),
            raw=market,
            live_state=live_state,
            market_type=market_type,
            totals_strike=totals_strike,
        )

