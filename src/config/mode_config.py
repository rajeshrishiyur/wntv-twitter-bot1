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


def _apply_policy_overlay(config: dict[str, Any]) -> dict[str, Any]:
    policy = config.get("policy") or {}
    active = str(policy.get("active_version") or "").strip()
    versions = policy.get("versions") or {}
    if not active or active not in versions:
        return config
    out = deepcopy(config)
    selected = versions.get(active) or {}
    for section in ("trading", "risk", "learning", "markets", "automation", "strategy"):
        overlay = selected.get(section)
        if overlay:
            out[section] = _merge_section(out.get(section, {}), overlay)
    out.setdefault("policy", {})["active_version"] = active
    out["policy"]["selected"] = selected
    return out


def effective_config(config: dict[str, Any], mode: str) -> dict[str, Any]:
    """Return config with mode-specific overlays applied.

    When ``paper.aggressive`` is true and mode is ``paper``, merges ``paper``
    sub-keys into ``trading``, ``risk``, and ``learning``.
    """
    base = _apply_policy_overlay(config)

    if mode in ("live", "live_dry"):
        live_auto = base.get("live_auto") or {}
        if not live_auto.get("enabled"):
            return base
        out = deepcopy(base)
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
        return base

    paper = base.get("paper") or {}
    if not paper.get("aggressive"):
        return base

    out = deepcopy(base)
    for section in ("trading", "risk", "learning", "markets"):
        overlay = paper.get(section)
        if overlay:
            out[section] = _merge_section(out.get(section, {}), overlay)
    if paper.get("daily_profit_target_usd") is not None:
        target = float(paper["daily_profit_target_usd"])
        out.setdefault("trading", {})["daily_profit_target_usd"] = target
        out.setdefault("risk", {})["daily_profit_target_usd"] = target
    return out
