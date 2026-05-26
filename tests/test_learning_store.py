"""Tests for signal outcome learning in TradingStore."""

from __future__ import annotations

import pytest

from src.data.trading_store import TradingStore


@pytest.fixture
def store(tmp_path):
    s = TradingStore(str(tmp_path / "learning.db"), initial_bankroll=1000.0)
    yield s
    s.close()


def test_record_signal_outcome_and_stats(store):
    store.record_signal_outcome(
        outcome_id="o1",
        signal_id="s1",
        ticker="KXNBAGAME-TEST",
        sport="nba",
        pattern_type="channel_breakout",
        entry_price=0.55,
        exit_price=0.62,
        pnl=0.07,
        entry_timestamp=1_700_000_000.0,
        exit_timestamp=1_700_001_000.0,
        exit_reason="Std-dev exit",
    )
    store.record_signal_outcome(
        outcome_id="o2",
        signal_id="s2",
        ticker="KXNBAGAME-TEST2",
        sport="nba",
        pattern_type="channel_breakout",
        entry_price=0.60,
        exit_price=0.54,
        pnl=-0.06,
        entry_timestamp=1_700_000_100.0,
        exit_timestamp=1_700_001_100.0,
        exit_reason="Hard stop-loss",
    )
    store.record_signal_outcome(
        outcome_id="o3",
        signal_id="s3",
        ticker="KXATPMATCH-TEST",
        sport="atp",
        pattern_type="momentum",
        entry_price=0.70,
        exit_price=0.75,
        pnl=0.05,
        entry_timestamp=1_700_000_200.0,
        exit_timestamp=1_700_001_200.0,
        exit_reason="Std-dev exit",
    )

    outcomes = store.list_signal_outcomes(limit=10)
    assert len(outcomes) == 3
    assert outcomes[0].outcome in ("win", "loss")

    stats = store.get_pattern_stats()
    by_key = {(s["pattern_type"], s["sport"]): s for s in stats}
    ch_nba = by_key[("channel_breakout", "nba")]
    assert ch_nba["trades"] == 2
    assert ch_nba["wins"] == 1
    assert ch_nba["losses"] == 1
    assert ch_nba["win_rate"] == pytest.approx(0.5)
    assert ch_nba["total_pnl"] == pytest.approx(0.01)

    mom_atp = by_key[("momentum", "atp")]
    assert mom_atp["wins"] == 1
    assert mom_atp["win_rate"] == pytest.approx(1.0)


def test_pattern_confidence_multiplier(store):
    for i in range(6):
        store.record_signal_outcome(
            outcome_id=f"o{i}",
            signal_id=f"s{i}",
            ticker="KXNBAGAME-X",
            sport="nba",
            pattern_type="bull_flag",
            entry_price=0.50,
            exit_price=0.55 if i < 4 else 0.45,
            pnl=0.05 if i < 4 else -0.05,
            entry_timestamp=float(i),
            exit_timestamp=float(i + 100),
        )
    mult = store.get_pattern_confidence_multiplier("bull_flag", "nba", min_samples=5)
    assert 0.85 <= mult <= 1.15
    assert mult > 1.0  # 4/6 wins


def test_snapshot_includes_pattern_stats(store):
    store.record_signal_outcome(
        outcome_id="o1",
        signal_id="s1",
        ticker="KXIPLGAME-TEST",
        sport="ipl",
        pattern_type="double_bottom",
        entry_price=0.40,
        exit_price=0.48,
        pnl=0.08,
        entry_timestamp=1.0,
        exit_timestamp=2.0,
    )
    snap = store.snapshot()
    assert "pattern_stats" in snap
    assert len(snap["pattern_stats"]) >= 1
