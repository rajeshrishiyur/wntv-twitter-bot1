#!/usr/bin/env python3
"""Guarded weekly policy tuning helper.

Reads recent signal outcomes and proposes a conservative policy overlay update.
It never writes config directly unless --write is passed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import time
import yaml


def load_stats(db_path: Path, lookback_days: int) -> tuple[int, float, float]:
    conn = sqlite3.connect(str(db_path))
    try:
        since = time.time() - lookback_days * 86400
        row = conn.execute(
            """
            SELECT COUNT(*) AS n, AVG(pnl) AS avg_pnl, SUM(pnl) AS total_pnl
            FROM signal_outcomes
            WHERE exit_timestamp >= ?
            """,
            (since,),
        ).fetchone()
        n = int(row[0] or 0)
        avg = float(row[1] or 0.0)
        total = float(row[2] or 0.0)
        return n, avg, total
    finally:
        conn.close()


def propose_policy(base_cfg: dict, n: int, avg_pnl: float, total_pnl: float) -> dict:
    policy_name = f"auto_weekly_{time.strftime('%Y%m%d')}"
    if n < 30 or total_pnl <= 0:
        # Not enough confidence: tighten risk.
        tune = {
            "risk": {"max_risk_per_trade_pct": 2.0, "max_total_exposure_usd": 5.0},
            "learning": {"min_prob_profitable": 0.66, "min_confidence_tier": "A"},
        }
    else:
        # Positive sample: slight loosening, still conservative.
        tune = {
            "risk": {"max_risk_per_trade_pct": 3.0, "max_total_exposure_usd": 8.0},
            "learning": {"min_prob_profitable": 0.62, "min_confidence_tier": "A"},
        }
    out = dict(base_cfg)
    out.setdefault("policy", {})
    out["policy"].setdefault("versions", {})
    out["policy"]["versions"][policy_name] = tune
    out["policy"]["active_version"] = policy_name
    out["policy"]["last_auto_tune"] = {
        "samples": n,
        "avg_pnl": round(avg_pnl, 5),
        "total_pnl": round(total_pnl, 4),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Weekly guarded policy tuner")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--db", default="data/trading.db")
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    db_path = Path(args.db)
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    n, avg_pnl, total_pnl = load_stats(db_path, args.lookback_days)
    proposed = propose_policy(cfg, n, avg_pnl, total_pnl)
    print(
        f"samples={n} avg_pnl={avg_pnl:.5f} total_pnl={total_pnl:.4f} "
        f"-> active={proposed.get('policy', {}).get('active_version')}"
    )
    if args.write:
        cfg_path.write_text(yaml.safe_dump(proposed, sort_keys=False))
        print(f"updated {cfg_path}")


if __name__ == "__main__":
    main()

