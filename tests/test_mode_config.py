from src.config.mode_config import effective_config


def test_paper_aggressive_merges_risk_and_trading():
    cfg = {
        "trading": {"mode": "paper", "default_order_count": 75, "poll_interval_seconds": 8},
        "risk": {"max_open_positions": 3, "max_total_exposure_usd": 300},
        "learning": {"probe_multiplier": 0.5},
        "paper": {
            "aggressive": True,
            "daily_profit_target_usd": 50.0,
            "trading": {"default_order_count": 100, "poll_interval_seconds": 5},
            "risk": {"max_open_positions": 5, "max_total_exposure_usd": 600},
            "learning": {"probe_multiplier": 1.0},
        },
    }
    eff = effective_config(cfg, "paper")
    assert eff["trading"]["default_order_count"] == 100
    assert eff["trading"]["poll_interval_seconds"] == 5
    assert eff["risk"]["max_open_positions"] == 5
    assert eff["risk"]["max_total_exposure_usd"] == 600
    assert eff["learning"]["probe_multiplier"] == 1.0
    assert eff["risk"]["daily_profit_target_usd"] == 50.0


def test_live_mode_ignores_paper_overlay():
    cfg = {
        "paper": {"aggressive": True, "risk": {"max_open_positions": 5}},
        "risk": {"max_open_positions": 3},
    }
    eff = effective_config(cfg, "live")
    assert eff["risk"]["max_open_positions"] == 3


def test_live_auto_overlay_applies_for_live_modes():
    cfg = {
        "trading": {"default_order_count": 5},
        "risk": {"max_open_positions": 3},
        "live_auto": {
            "enabled": True,
            "daily_profit_target_usd": 200.0,
            "trading": {"default_order_count": 1},
            "risk": {"max_open_positions": 1, "min_cash_reserve_usd": 5.0},
            "automation": {"max_api_failures_before_halt": 3},
        },
    }
    eff = effective_config(cfg, "live_dry")
    assert eff is not cfg
    assert eff["trading"]["default_order_count"] == 1
    assert eff["risk"]["max_open_positions"] == 1
    assert eff["risk"]["daily_profit_target_usd"] == 200.0
    assert eff["automation"]["max_api_failures_before_halt"] == 3


def test_policy_overlay_applies_before_mode_overlay():
    cfg = {
        "policy": {
            "active_version": "v2",
            "versions": {
                "v2": {
                    "risk": {"max_open_positions": 1},
                    "learning": {"min_confidence_tier": "A"},
                }
            },
        },
        "risk": {"max_open_positions": 3},
        "learning": {"min_confidence_tier": "B"},
    }
    eff = effective_config(cfg, "paper")
    assert eff["risk"]["max_open_positions"] == 1
    assert eff["learning"]["min_confidence_tier"] == "A"
