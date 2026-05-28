"""Mode-specific config overlays (e.g. aggressive paper trading)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def _merge_section(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_section(merged[key], value)
        else:
            merged[key] = value
    return merged


def effective_config(config: dict[str, Any], mode: str) -> dict[str, Any]:
    """Return config with mode-specific overlays applied.

    When ``paper.aggressive`` is true and mode is ``paper``, merges ``paper``
    sub-keys into ``trading``, ``risk``, and ``learning``.
    """
    if mode in ("live", "live_dry"):
        live_auto = config.get("live_auto") or {}
        if not live_auto.get("enabled"):
            return config
        out = deepcopy(config)
        for section in ("trading", "risk", "learning", "markets", "automation"):
            overlay = live_auto.get(section)
            if overlay:
                out[section] = _merge_section(out.get(section, {}), overlay)
        if live_auto.get("daily_profit_target_usd") is not None:
            target = float(live_auto["daily_profit_target_usd"])
            out.setdefault("trading", {})["daily_profit_target_usd"] = target
            out.setdefault("risk", {})["daily_profit_target_usd"] = target
        return out

    if mode != "paper":
        return config

    paper = config.get("paper") or {}
    if not paper.get("aggressive"):
        return config

    out = deepcopy(config)
    for section in ("trading", "risk", "learning", "markets"):
        overlay = paper.get(section)
        if overlay:
            out[section] = _merge_section(out.get(section, {}), overlay)
    if paper.get("daily_profit_target_usd") is not None:
        target = float(paper["daily_profit_target_usd"])
        out.setdefault("trading", {})["daily_profit_target_usd"] = target
        out.setdefault("risk", {})["daily_profit_target_usd"] = target
    return out
