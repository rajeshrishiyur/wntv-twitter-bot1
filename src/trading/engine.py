"""Trading engine — orchestrates scan → strategy → execution."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional, Union

from src.data.nba_live import NBALiveClient
from src.data.tennis_live import TennisLiveClient
from src.data.price_store import PriceStore
from src.data.totals_observations import (
    TotalsObservationLogger,
    build_observation_record,
)
from src.data.trading_store import TradingStore
from src.kalshi.client import KalshiClient
from src.markets.baseline import BaselineTracker
from src.markets.scanner import MarketScanner, QualifiedMarket
from src.strategy.system1 import System1Engine
from src.strategy.system2_totals import System2TotalsEngine
from src.strategy.system4_kinetic import System4KineticEngine
from src.strategy.skip_filters import SkipFilterConfig
from src.strategy.signals import Signal, SignalType
from src.trading.alerts import AlertBroker
from src.trading.learning_gate import LearningGate
from src.trading.live import LiveBroker
from src.trading.paper import PaperBroker
from src.config.mode_config import effective_config
from src.trading.risk import RiskManager

logger = logging.getLogger(__name__)

Broker = Union[AlertBroker, PaperBroker, LiveBroker]


class TradingEngine:
    """Main loop: scan markets, update prices, evaluate strategy, execute."""

    def __init__(
        self,
        client: KalshiClient,
        config: dict[str, Any],
        mode: str = "paper",
    ):
        self.client = client
        self.config = config
        self.mode = mode
        self.effective_config = effective_config(config, mode)

        market_cfg = self.effective_config.get("markets", {})
        api_cfg = config.get("kalshi_api", {})
        self.scanner = MarketScanner(
            client=client,
            allowed_sports=market_cfg.get("sports", ["nba", "ncaab", "wnba", "atp", "wta"]),
            min_volume_dollars=market_cfg.get("min_volume_dollars", 2_000_000),
            status=market_cfg.get("status", "open"),
            series_tickers=market_cfg.get("bot_series") or market_cfg.get("series_tickers"),
            max_pages_per_series=market_cfg.get("max_pages_per_series", 3),
            page_size=market_cfg.get("page_size", 50),
            page_delay_seconds=float(market_cfg.get("page_delay_seconds", 0.6)),
            live_only=bool(market_cfg.get("live_only", True)),
            live_window_hours=float(market_cfg.get("live_window_hours", 8.0)),
            include_all_sports_scan=bool(market_cfg.get("include_all_sports_scan", True)),
            max_global_scan_pages=int(market_cfg.get("max_global_scan_pages", 6)),
        )

        data_cfg = config.get("data", {})
        trading_cfg = self.effective_config.get("trading", {})
        self.price_store = PriceStore(
            sqlite_path=data_cfg.get("sqlite_path"),
            max_ticks_in_memory=data_cfg.get("max_ticks_in_memory", 500),
        )
        self.trading_store = TradingStore(
            sqlite_path=data_cfg.get("trading_db_path", "data/trading.db"),
            initial_bankroll=float(trading_cfg.get("initial_bankroll", 1000.0)),
        )

        self.baseline_tracker = BaselineTracker()
        strat_cfg = self.config.get("strategy", {}).get("system1", {})
        risk_cfg = self.effective_config.get("risk", {})
        self.risk = RiskManager.from_config(
            self.effective_config,
            bankroll_usd=float(trading_cfg.get("initial_bankroll", 1000.0)),
        )
        self.learning_gate = LearningGate.from_config(
            self.effective_config, store=self.trading_store
        )
        exit_cfg = strat_cfg.get("exit", {})
        self.strategy = System1Engine(
            baseline_tracker=self.baseline_tracker,
            pattern_params=config.get("patterns", {}),
            std_dev_window=strat_cfg.get("std_dev_window", 20),
            std_dev_exit_multiplier=strat_cfg.get("std_dev_exit_multiplier", 1.0),
            min_price_ticks=strat_cfg.get("min_price_ticks", 10),
            stop_loss_pct=float(risk_cfg.get("stop_loss_pct", 0.08)),
            skip_config=SkipFilterConfig.from_dict(config.get("skip_filters", {})),
            breakeven_after_gain=float(exit_cfg.get("breakeven_after_gain", 0.05)),
            lock_in_after_gain=float(exit_cfg.get("lock_in_after_gain", 0.10)),
            lock_in_amount=float(exit_cfg.get("lock_in_amount", 0.05)),
            max_yes_exit_price=float(exit_cfg.get("max_yes_exit_price", 0.90)),
            min_no_exit_price=float(exit_cfg.get("min_no_exit_price", 0.10)),
            reverse_pattern_exit_enabled=bool(
                exit_cfg.get("reverse_pattern_exit_enabled", True)
            ),
            fib_exit_enabled=bool(exit_cfg.get("fib_exit_enabled", True)),
            fib_retrace_level=float(exit_cfg.get("fib_retrace_level", 0.5)),
            min_swing_for_fib=float(exit_cfg.get("min_swing_for_fib", 0.05)),
            scale_out_enabled=bool(exit_cfg.get("scale_out_enabled", True)),
            scale_out_trigger_sigmas=float(exit_cfg.get("scale_out_trigger_sigmas", 1.0)),
            scale_out_trigger_yes_price=float(exit_cfg.get("scale_out_trigger_yes_price", 0.0)),
            scale_out_trigger_no_price=float(exit_cfg.get("scale_out_trigger_no_price", 0.0)),
            scale_out_fraction=float(exit_cfg.get("scale_out_fraction", 0.70)),
            runner_ceiling=float(exit_cfg.get("runner_ceiling", 0.99)),
            runner_floor=float(exit_cfg.get("runner_floor", 0.01)),
            runner_std_dev_multiplier=float(exit_cfg.get("runner_std_dev_multiplier", 0.5)),
            breakeven_after_gain_pct=float(exit_cfg.get("breakeven_after_gain_pct", 0.08)),
            lock_in_after_gain_pct=float(exit_cfg.get("lock_in_after_gain_pct", 0.15)),
            lock_in_pct_of_peak=float(exit_cfg.get("lock_in_pct_of_peak", 0.50)),
            max_profit_giveback_pct=float(exit_cfg.get("max_profit_giveback_pct", 0.35)),
            min_peak_for_giveback=float(exit_cfg.get("min_peak_for_giveback", 0.06)),
            scale_out_min_gain_pct=float(exit_cfg.get("scale_out_min_gain_pct", 0.10)),
            fib_retrace_after_scale_out=float(exit_cfg.get("fib_retrace_after_scale_out", 0.382)),
            pattern_trail_multipliers={
                **{
                    "momentum": 0.75,
                    "channel_breakout": 0.85,
                    "bull_flag": 1.0,
                    "double_bottom": 1.10,
                    "double_bottom_baseline_cross": 1.0,
                },
                **(exit_cfg.get("pattern_trail_multipliers") or {}),
            },
            min_signal_price=float(strat_cfg.get("min_signal_price", 0.05)),
            max_signal_price=float(strat_cfg.get("max_signal_price", 0.95)),
        )

        # System 2: NBA totals fair-value strategy. Optional — only spun up
        # if `strategy.system2_totals.enabled` is true in config. When enabled,
        # the engine dispatches markets where market_type == "totals" to this
        # strategy and uses an NBALiveClient for live game state.
        sys2_cfg = config.get("strategy", {}).get("system2_totals", {}) or {}
        self.totals_strategy: Optional[System2TotalsEngine] = None
        self.nba_live: Optional[NBALiveClient] = None
        # Append-only fair-value observation log for offline calibration.
        # Disabled (no-op) when system2 is off or no path is configured.
        obs_path = sys2_cfg.get("observations_log_path") or (
            "data/totals_observations.jsonl" if sys2_cfg.get("enabled") else None
        )
        self.totals_obs_log = TotalsObservationLogger(
            path=obs_path,
            enabled=bool(sys2_cfg.get("enabled", False))
            and bool(sys2_cfg.get("log_observations", True)),
        )
        if sys2_cfg.get("enabled", False):
            self.totals_strategy = System2TotalsEngine.from_config(sys2_cfg)
            feed_cfg = sys2_cfg.get("feed") or {}
            self.nba_live = NBALiveClient(
                ttl_seconds=float(feed_cfg.get("ttl_seconds", 3.0)),
                request_timeout=float(feed_cfg.get("request_timeout_seconds", 5.0)),
                prefer_fallback=str(feed_cfg.get("primary", "cdn.nba.com")).lower()
                != "cdn.nba.com",
            )
            logger.info(
                "System 2 (totals) enabled: min_edge=%.3f sigma=%.2f halftime_only=%s "
                "observations_log=%s",
                self.totals_strategy.min_edge,
                self.totals_strategy.sigma_per_min,
                self.totals_strategy.enable_after_halftime_only,
                self.totals_obs_log.path or "off",
            )

        # System 4: Kinetic Momentum strategy
        sys4_cfg = config.get("strategy", {}).get("system4_kinetic", {}) or {}
        self.kinetic_strategy: Optional[System4KineticEngine] = None
        self.tennis_live: Optional[TennisLiveClient] = None
        
        if sys4_cfg.get("enabled", False):
            self.kinetic_strategy = System4KineticEngine.from_config(sys4_cfg)
            # Ensure nba_live is initialized if System 4 is on but System 2 is off
            if self.nba_live is None and "nba" in self.kinetic_strategy.sports:
                feed_cfg = sys2_cfg.get("feed") or {}
                self.nba_live = NBALiveClient(
                    ttl_seconds=float(feed_cfg.get("ttl_seconds", 3.0)),
                    request_timeout=float(feed_cfg.get("request_timeout_seconds", 5.0)),
                    prefer_fallback=str(feed_cfg.get("primary", "cdn.nba.com")).lower()
                    != "cdn.nba.com",
                )
            
            # Initialize TennisLiveClient if tennis is enabled for System 4
            if any(s in self.kinetic_strategy.sports for s in ["atp", "wta", "tennis"]):
                self.tennis_live = TennisLiveClient(
                    ttl_seconds=5.0,
                    request_timeout=5.0
                )
            logger.info("System 4 (Kinetic Momentum) enabled: threshold=%.2f, sports=%s", 
                        self.kinetic_strategy.momentum_threshold, self.kinetic_strategy.sports)

        self.poll_interval = trading_cfg.get("poll_interval_seconds", 5)
        self.price_refresh_batch_size = int(trading_cfg.get("price_refresh_batch_size", 15))
        self.bot_series = market_cfg.get("bot_series", {})
        auto_cfg = self.effective_config.get("automation", {})
        self.max_markets_per_sport = int(auto_cfg.get("max_markets_per_sport", 12))
        self.min_market_volume_live = float(auto_cfg.get("min_market_volume_live", 250000))
        self.max_entry_spread_pct = float(
            self.effective_config.get("risk", {}).get("max_spread_pct", 0.10)
        )
        self.broker = self._create_broker(mode, trading_cfg)
        self._sync_strategy_with_open_positions()
        self.markets: list[QualifiedMarket] = []
        self.active_markets: list[QualifiedMarket] = []
        self._price_refresh_index = 0
        self._last_scan_attempt = 0.0
        self._running = False

    def _sync_strategy_with_open_positions(self) -> None:
        """Restore strategy IN_POSITION state for any positions that survived restart.

        Without this, restoring an open position from SQLite leaves the strategy
        engine thinking it has nothing to manage. No exits (trailing, ceiling, 2T,
        hard stop) would ever fire — the position would only close on manual
        intervention. We seed SideState from the stored position so the new
        trailing-exit logic protects in-flight winners across restarts.

        Totals positions (ticker starts with ``KXNBATOTAL``) are routed into
        :class:`System2TotalsEngine` instead of System 1 so the right strategy
        manages exits.
        """
        if not self.trading_store:
            return
        try:
            from src.strategy.system1 import MarketState, SideState  # local import to avoid cycle
            from src.strategy.system2_totals import TotalsState
            stored = self.trading_store.list_positions() or []
            if not stored:
                return
            for sp in stored:
                if sp.ticker.upper().startswith("KXNBATOTAL") and self.totals_strategy is not None:
                    pos = self.totals_strategy._get_position_state(sp.ticker)
                    pos.state = (
                        TotalsState.IN_POSITION_YES
                        if sp.side == "yes"
                        else TotalsState.IN_POSITION_NO
                    )
                    pos.entry_price = sp.entry_price
                    continue
                state = self.strategy._get_side_state(sp.ticker, sp.side)
                state.state = MarketState.IN_POSITION
                state.entry_price = sp.entry_price
                # Prefer persisted peak/trough when available — those preserve
                # the high-water mark across restarts. Fall back to the better
                # of (entry, current) when peak/trough haven't been recorded yet
                # (e.g. positions opened before this migration).
                live = sp.current_price if sp.current_price > 0 else sp.entry_price
                if sp.side == "yes":
                    state.peak_price = max(sp.peak_price or 0.0, sp.entry_price, live)
                    state.trough_price = sp.entry_price
                else:
                    candidates = [c for c in (sp.trough_price, sp.entry_price, live) if c > 0]
                    state.trough_price = min(candidates) if candidates else sp.entry_price
                    state.peak_price = sp.entry_price
                state.last_pattern = "restored"
                # Also seed baseline from entry price so evaluate() doesn't bail
                # before it can run exit logic.
                self.baseline_tracker.ensure_from_price(
                    sp.ticker, sp.side, sp.entry_price, sp.ticker
                )
            logger.info(
                "Synced strategy state with %d restored position(s) — exit rules active",
                len(stored),
            )
        except Exception as exc:
            logger.warning("Could not sync strategy with restored positions: %s", exc)

    def _create_broker(self, mode: str, trading_cfg: dict) -> Broker:
        import os

        if mode == "alerts":
            return AlertBroker(
                webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
                store=self.trading_store,
                mode=mode,
            )
        if mode in ("live", "live_dry"):
            # live_dry uses the real Kalshi API for prices/balance/positions but
            # short-circuits actual order placement — use it to validate the
            # full live pipeline against real data before risking capital.
            dry_run = mode == "live_dry"
            return LiveBroker(
                client=self.client,
                max_position_size=int(
                    os.getenv("MAX_POSITION_SIZE", trading_cfg.get("max_position_size", 10))
                ),
                max_daily_loss=float(
                    os.getenv("MAX_DAILY_LOSS", trading_cfg.get("max_daily_loss", 100.0))
                ),
                default_count=trading_cfg.get("default_order_count", 1),
                live_enabled=os.getenv("LIVE_ENABLED", "false").lower() == "true",
                store=self.trading_store,
                risk=self.risk,
                learning_gate=self.learning_gate,
                cooldown_after_stop_seconds=float(
                    self.effective_config.get("risk", {}).get(
                        "cooldown_after_stop_seconds", 300
                    )
                ),
                max_api_failures_before_halt=int(
                    self.effective_config.get("automation", {}).get(
                        "max_api_failures_before_halt", 3
                    )
                ),
                max_order_failures_before_halt=int(
                    self.effective_config.get("automation", {}).get(
                        "max_order_failures_before_halt", 3
                    )
                ),
                max_quote_age_seconds=float(
                    self.effective_config.get("automation", {}).get(
                        "max_quote_age_seconds", 25.0
                    )
                ),
                session_start_hour_utc=int(
                    self.effective_config.get("automation", {}).get(
                        "session_start_hour_utc", 0
                    )
                ),
                session_end_hour_utc=int(
                    self.effective_config.get("automation", {}).get(
                        "session_end_hour_utc", 24
                    )
                ),
                dry_run=dry_run,
            )
        broker = PaperBroker(
            default_count=trading_cfg.get("default_order_count", 1),
            store=self.trading_store,
            mode=mode,
            risk=self.risk,
            learning_gate=self.learning_gate,
        )
        risk_cfg = self.effective_config.get("risk", {})
        broker.cooldown_after_stop_seconds = float(
            risk_cfg.get("cooldown_after_stop_seconds", 300.0)
        )
        return broker

    def scan_markets(self) -> list[QualifiedMarket]:
        limit = self.effective_config.get("markets", {}).get("bot_scan_limit", 50)
        self.markets = self.scanner.scan(limit=limit)
        self.active_markets = self._select_active_markets(self.markets)
        for market in self.active_markets:
            self._seed_price_from_market(market)
        # Cache human-readable titles so the dashboard can show "Rublev vs Buse"
        # instead of "KXATPMATCH-26MAY24BUSRUB-RUB" next to positions/trades.
        if self.trading_store:
            for market in self.markets:
                if market.title:
                    self.trading_store.upsert_market_title(
                        ticker=market.ticker,
                        title=market.title,
                        event_ticker=market.event_ticker,
                        sport=market.sport,
                    )
        logger.info(
            "Tracking %d game markets for signals (from %d scanned)",
            len(self.active_markets),
            len(self.markets),
        )
        return self.markets

    def _select_active_markets(self, markets: list[QualifiedMarket]) -> list[QualifiedMarket]:
        """Prefer live game markets (playoff/ match) over season-long futures."""
        prefixes: list[str] = []
        for sport in self.effective_config.get("markets", {}).get(
            "sports", ["nba", "ncaab", "wnba", "atp", "wta"]
        ):
            prefixes.extend(self.bot_series.get(sport, []))
        if not prefixes:
            prefixes = [
                "KXNBAGAME",
                "KXNBATOTAL",
                "KXNCAABGAME",
                "KXWNBAGAME",
                "KXATPMATCH",
                "KXATPGAME",
                "KXTENNISGRANDSLAM",
                "KXDDFMENSINGLES",
                "KXWTAMATCH",
                "KXWTAGAME",
            ]

        active = [
            m for m in markets
            if any(m.series_ticker.upper().startswith(p.upper()) or p.upper() in m.ticker.upper()
                   for p in prefixes)
        ]
        if not active:
            active = list(markets)
        # Live automation narrows to liquid, tight-spread markets first.
        narrowed: list[QualifiedMarket] = []
        by_sport: dict[str, int] = {}
        for m in sorted(active, key=lambda x: x.volume_dollars, reverse=True):
            if m.volume_dollars < self.min_market_volume_live:
                continue
            if m.yes_bid > 0 and m.yes_ask > m.yes_bid:
                mid = (m.yes_bid + m.yes_ask) / 2.0
                spread_pct = (m.yes_ask - m.yes_bid) / max(mid, 0.01)
                if spread_pct > self.max_entry_spread_pct:
                    continue
            sport_count = by_sport.get(m.sport, 0)
            if sport_count >= self.max_markets_per_sport:
                continue
            narrowed.append(m)
            by_sport[m.sport] = sport_count + 1
        if narrowed:
            return narrowed
        active.sort(key=lambda m: m.volume_dollars, reverse=True)
        return active

    def _seed_price_from_market(self, market: QualifiedMarket) -> None:
        mid = market.last_price
        if market.yes_bid and market.yes_ask:
            mid = (market.yes_bid + market.yes_ask) / 2
        if mid:
            self.price_store.add(market.ticker, mid, time.time())

    def _update_price(self, market: QualifiedMarket, *, fetch_live: bool = False) -> None:
        if not fetch_live:
            self._seed_price_from_market(market)
            return
        try:
            resp = self.client.get_market(market.ticker)
            m = resp.get("market", resp)
            yes_bid = float(m.get("yes_bid_dollars") or market.yes_bid or 0)
            yes_ask = float(m.get("yes_ask_dollars") or market.yes_ask or 0)
            mid = (yes_bid + yes_ask) / 2 if yes_bid and yes_ask else market.last_price
            market.yes_bid = yes_bid
            market.yes_ask = yes_ask
            market.last_price = mid
            self.price_store.add(market.ticker, mid, time.time())
            if isinstance(self.broker, PaperBroker):
                self.broker.update_quotes(market.ticker, yes_bid, yes_ask)
        except Exception as exc:
            logger.warning("Price update failed for %s: %s", market.ticker, exc)
            self._seed_price_from_market(market)

    def _process_market(self, market: QualifiedMarket) -> list[Signal]:
        # Dispatch by market_type. Totals (System 2) need a live game-state
        # snapshot from cdn.nba.com; moneylines (System 1) work off the price
        # tick history already in the PriceStore.
        produced: list[tuple[Signal, Any]] = []

        if (
            market.market_type == "totals"
            and market.sport == "nba"
            and self.totals_strategy is not None
            and self.nba_live is not None
        ):
            signals, source_strategy = self._evaluate_totals(market)
            produced.extend((s, source_strategy) for s in signals)
        else:
            # Evaluate with System 1
            sys1_signals = self.strategy.evaluate(
                ticker=market.ticker,
                side="yes",
                price_store=self.price_store,
                market_title=market.title,
            )
            produced.extend((s, self.strategy) for s in sys1_signals)

            # Also evaluate with System 4 (Kinetic) if enabled and moneyline
            if (
                market.market_type == "moneyline"
                and self.kinetic_strategy is not None
                and market.sport in self.kinetic_strategy.sports
            ):
                gs = None
                if market.sport == "nba" and self.nba_live is not None:
                    gs = self.nba_live.get_state_for(market.event_ticker or market.ticker)
                elif market.sport in ["atp", "wta", "tennis"] and self.tennis_live is not None:
                    gs = self.tennis_live.get_state_for(market.event_ticker or market.ticker)
                    
                if gs is not None:
                    kinetic_signals = self.kinetic_strategy.evaluate(market, gs)
                    if kinetic_signals:
                        produced.extend((s, self.kinetic_strategy) for s in kinetic_signals)

        # Arbitration: never allow multiple ENTER_* orders on same ticker/side
        # in the same cycle from different strategies.
        chosen_entries: dict[tuple[str, str], tuple[Signal, Any, float]] = {}
        passthrough: list[tuple[Signal, Any]] = []
        for signal, source_strategy in produced:
            if signal.signal_type not in (SignalType.ENTER_LONG, SignalType.ENTER_SHORT):
                passthrough.append((signal, source_strategy))
                continue
            key = (signal.ticker, signal.side)
            # Prefer explicit score, then confidence proxy, then source priority.
            score = float(signal.metadata.get("edge_score", 0.0) or 0.0)
            if score == 0.0:
                score = float(signal.metadata.get("momentum_diff", 0.0) or 0.0)
            source_bonus = 0.2 if source_strategy is self.kinetic_strategy else 0.1
            total_score = score + source_bonus
            prev = chosen_entries.get(key)
            if prev is None or total_score > prev[2]:
                chosen_entries[key] = (signal, source_strategy, total_score)

        selected: list[tuple[Signal, Any]] = passthrough + [
            (v[0], v[1]) for v in chosen_entries.values()
        ]

        for signal, source_strategy in selected:
            self.broker.handle_signal(signal)
            # If the broker rejected an entry (cooldown, learning, risk, etc.),
            # tell the responsible strategy to roll its state back. Without
            # this, the strategy keeps tracking as if a position were open
            # and emits phantom SCALE_OUT / EXIT signals later.
            rejected = getattr(self.broker, "last_entry_rejected", None)
            if rejected and hasattr(source_strategy, "reject_entry"):
                rej_ticker, rej_side = rejected
                source_strategy.reject_entry(rej_ticker, rej_side)
                self.broker.last_entry_rejected = None
        # Peak/trough persistence is a System 1 concern only; totals don't
        # track those watermarks.
        if any(source is self.strategy for _, source in selected):
            self._persist_position_extremes(market.ticker, "yes")
        return [s for s, _ in selected]

    def _evaluate_totals(
        self, market: QualifiedMarket
    ) -> tuple[list[Signal], "System2TotalsEngine"]:
        """Evaluate a totals market against the System 2 fair-value model.

        Also logs a fair-value observation record for offline calibration when
        the observations log is enabled, regardless of whether a signal fires.
        """
        gs = self.nba_live.get_state_for(market.event_ticker or market.ticker)
        if gs is None or gs.status not in ("live", "halftime"):
            return [], self.totals_strategy
        ladder_strikes = self._totals_ladder_strikes(market)
        signals = self.totals_strategy.evaluate(
            market=market,
            game_state=gs,
            ladder_strikes=ladder_strikes,
        )
        # Emit an observation row for calibration. Computing the fair value
        # snapshot is cheap (one Normal CDF) so we don't try to deduplicate
        # across ticks — the offline analyzer will downsample as needed.
        if self.totals_obs_log:
            try:
                fv = self.totals_strategy.fair_value_snapshot(market, gs, ladder_strikes)
                if fv is not None:
                    no_ask = max(0.0, 1.0 - market.yes_bid) if market.yes_bid > 0 else 1.0
                    record = build_observation_record(
                        market=market,
                        game_state=gs,
                        fair_value=fv,
                        edge_yes=fv.fair_p - market.yes_ask,
                        edge_no=(1.0 - fv.fair_p) - no_ask,
                    )
                    self.totals_obs_log.log(record)
            except Exception as exc:
                logger.debug("Observation log write failed: %s", exc)
        return signals, self.totals_strategy

    def _totals_ladder_strikes(self, market: QualifiedMarket) -> list[float]:
        """Collect every totals strike for the same Kalshi event_ticker.

        Used to derive bucket bounds from neighbouring strikes on the ladder.
        """
        if not market.event_ticker:
            return [market.totals_strike] if market.totals_strike is not None else []
        strikes: list[float] = []
        for m in self.active_markets:
            if (
                m.market_type == "totals"
                and m.event_ticker == market.event_ticker
                and m.totals_strike is not None
            ):
                strikes.append(float(m.totals_strike))
        return sorted(set(strikes))

    def _persist_position_extremes(self, ticker: str, side: str) -> None:
        """Write the strategy's peak/trough watermarks into the positions table.

        This keeps the trailing-stop high-water mark across dashboard restarts.
        Without persistence, the peak gets re-seeded to whatever the price was
        at restart time, so a position that ran +20¢ before restart loses that
        protection on rehydrate.
        """
        if not self.trading_store:
            return
        try:
            from src.strategy.system1 import MarketState  # local import for cycle safety
            key = self.strategy._state_key(ticker, side)
            state = self.strategy._side_states.get(key)
            if state is None or state.state != MarketState.IN_POSITION:
                return
            pos_key = f"{ticker}:{side}"
            stored = next(
                (p for p in self.trading_store.list_positions() if p.pos_key == pos_key),
                None,
            )
            if stored is None:
                return
            self.trading_store.upsert_position(
                pos_key=pos_key,
                ticker=ticker,
                side=side,
                count=stored.count,
                entry_price=stored.entry_price,
                current_price=stored.current_price,
                unrealized_pnl=stored.unrealized_pnl,
                opened_at=stored.opened_at,
                peak_price=state.peak_price or 0.0,
                trough_price=state.trough_price or 0.0,
            )
        except Exception as exc:
            logger.debug("persist_position_extremes failed for %s: %s", ticker, exc)

    def _sync_dashboard_state(self) -> None:
        broker_status = self.broker.get_status()
        realized = float(broker_status.get("realized_pnl", 0) or 0)
        from src.dashboard.balance_sync import refresh_kalshi_balance

        self.trading_store.sync_bot_status(
            mode=self.mode,
            realized_pnl=realized,
            markets_tracked=len(self.active_markets),
        )
        refresh_kalshi_balance(
            self.trading_store,
            self.config,
            min_interval_seconds=float(
                self.config.get("dashboard", {}).get("balance_refresh_seconds", 10)
            ),
        )
        snap = self.trading_store.snapshot()
        bal = snap.get("kalshi_balance") or snap.get("bankroll")
        if bal and self.risk:
            self.risk.update_bankroll(float(bal))
        if isinstance(self.broker, PaperBroker):
            self.broker._sync_positions_to_store()

    def run_once(self) -> dict[str, Any]:
        if not self.markets:
            now = time.time()
            if now - self._last_scan_attempt > 60:
                self._last_scan_attempt = now
                try:
                    self.scan_markets()
                    self.trading_store.set_bot_runtime(error=None)
                except Exception as exc:
                    logger.warning("Initial scan in cycle failed: %s", exc)
                    self.trading_store.set_bot_runtime(error=str(exc))
                    return {"markets": 0, "signals": 0}
        elif not self.active_markets:
            self.active_markets = self._select_active_markets(self.markets)

        targets = self.active_markets or self.markets
        batch_size = min(self.price_refresh_batch_size, len(targets))
        refresh_set: set[str] = set()
        if batch_size > 0:
            for i in range(batch_size):
                idx = (self._price_refresh_index + i) % len(targets)
                refresh_set.add(targets[idx].ticker)
            self._price_refresh_index = (self._price_refresh_index + batch_size) % len(targets)

        all_signals: list[Signal] = []
        for market in targets:
            self._update_price(market, fetch_live=market.ticker in refresh_set)
            all_signals.extend(self._process_market(market))
        self._sync_dashboard_state()
        return {"markets": len(targets), "signals": len(all_signals)}

    async def run_loop(
        self,
        rescan_interval: Optional[int] = None,
        on_scan: Optional[Any] = None,
    ) -> None:
        self._running = True
        last_scan = 0.0
        if rescan_interval is None:
            rescan_interval = int(
                self.effective_config.get("markets", {}).get("rescan_interval_seconds", 120)
            )
        logger.info(
            "Starting engine in %s mode (rescan every %ds)",
            self.mode, rescan_interval,
        )

        while self._running:
            now = time.time()
            if now - last_scan > rescan_interval or not self.markets:
                if now - self._last_scan_attempt > 60:
                    self._last_scan_attempt = now
                    try:
                        self.scan_markets()
                        last_scan = now
                        self.trading_store.set_bot_runtime(error=None)
                        if on_scan:
                            on_scan()
                    except Exception as exc:
                        logger.warning("Market rescan failed: %s", exc)
                        self.trading_store.set_bot_runtime(error=str(exc))

            try:
                result = self.run_once()
                logger.debug("Cycle: %s", result)
            except Exception as exc:
                logger.warning("Engine cycle failed: %s", exc)
            await asyncio.sleep(self.poll_interval)

    def stop(self, close_stores: bool = True) -> None:
        self._running = False
        if close_stores:
            self.price_store.close()
            self.trading_store.close()

    def status(self) -> dict[str, Any]:
        broker_status = self.broker.get_status()
        snap = self.trading_store.snapshot()
        return {
            "mode": self.mode,
            "markets_tracked": len(self.active_markets or self.markets),
            "baselines": len(self.baseline_tracker.all_records()),
            **snap,
            **broker_status,
        }
