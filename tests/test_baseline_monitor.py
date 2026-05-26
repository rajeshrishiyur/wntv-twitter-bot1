"""Tests for baseline monitor helpers and BaselineTracker."""

from __future__ import annotations

import time

import pytest

from scripts.baseline_monitor import extract_mid_price
from src.data.price_store import PriceStore
from src.markets.baseline import (
    BaselineTracker,
    format_vs_baseline,
    pct_vs_baseline,
)


def test_pct_vs_baseline():
    assert pct_vs_baseline(0.55, 0.50) == pytest.approx(10.0)
    assert pct_vs_baseline(0.45, 0.50) == pytest.approx(-10.0)
    assert pct_vs_baseline(0.50, 0.0) == 0.0


def test_format_vs_baseline():
    text = format_vs_baseline(0.52, 0.50)
    assert "+4.00%" in text
    assert "52.0%" in text


def test_baseline_tracker_first_observation_only():
    tracker = BaselineTracker()
    r1 = tracker.ensure_from_price("KXTEST-1", "yes", 0.62, "Test market")
    r2 = tracker.ensure_from_price("KXTEST-1", "yes", 0.71, "Test market")
    assert r1.baseline_price == pytest.approx(0.62)
    assert r2.baseline_price == pytest.approx(0.62)


def test_extract_mid_price_yes_and_no():
    market = {
        "yes_bid_dollars": "0.48",
        "yes_ask_dollars": "0.52",
        "last_price_dollars": "0.50",
    }
    assert extract_mid_price(market, "yes") == pytest.approx(0.50)
    assert extract_mid_price(market, "no") == pytest.approx(0.50)


def test_price_store_feeds_monitor_ticks():
    store = PriceStore(max_ticks_in_memory=10)
    ticker = "MONITOR-TEST"
    base_ts = time.time()
    for i, p in enumerate([0.60, 0.58, 0.55, 0.57]):
        store.add(ticker, p, base_ts + i * 5)
    assert store.count(ticker) == 4
    assert store.latest(ticker).price == pytest.approx(0.57)
