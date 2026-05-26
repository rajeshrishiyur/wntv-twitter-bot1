"""Calibrate System 2 totals model from logged observations.

Usage::

    python -m scripts.calibrate_totals data/totals_observations.jsonl

What it does
------------
Reads the JSON-lines fair-value log, joins each observation against the
final settled total for that game (taken from the last observation per
game_id, where ``status == "final"``), and reports:

* Per-decile calibration: empirical bucket-hit rate vs predicted ``fair_p``
* MSE between predicted and realized indicator
* Coverage: did we observe ``status="final"`` for any games? If not we'll
  use the last observation's total as a proxy.
* Suggested ``sigma_per_min`` adjustment if the residual is systematically
  off.

This is a *diagnostic*, not a replacement for the offline pipeline. It's
designed to give a quick read after every gameday so you can decide whether
to drop ``min_edge`` from 0.99 (shadow) to 0.04 (live).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_observations(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def derive_final_totals(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Pick the maximum observed total per game_id as a proxy for the final.

    Prefer rows with ``status="final"`` when present; otherwise fall back to
    the most recent (highest ``elapsed_total``) row.
    """
    by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        game = (r.get("game") or {}).get("id")
        if not game:
            continue
        by_game[game].append(r)
    out: dict[str, int] = {}
    for game_id, game_rows in by_game.items():
        finals = [r for r in game_rows if (r.get("game") or {}).get("status") == "final"]
        if finals:
            out[game_id] = int((finals[-1].get("game") or {}).get("total_score") or 0)
            continue
        # Fall back to the latest observation
        latest = max(game_rows, key=lambda r: (r.get("game") or {}).get("elapsed_total") or 0)
        out[game_id] = int((latest.get("game") or {}).get("total_score") or 0)
    return out


def joined(rows: list[dict[str, Any]], finals: dict[str, int]) -> list[dict[str, Any]]:
    """Attach realized 'in_bucket' indicator to each observation."""
    out = []
    for r in rows:
        game_id = (r.get("game") or {}).get("id")
        if game_id not in finals:
            continue
        final_total = finals[game_id]
        low = r.get("bucket_low")
        high = r.get("bucket_high")
        # null low/high mean -inf/+inf
        in_bucket = (
            (low is None or final_total >= low)
            and (high is None or final_total < high)
        )
        out.append({**r, "final_total": final_total, "in_bucket": in_bucket})
    return out


def report_calibration(joined_rows: list[dict[str, Any]]) -> None:
    if not joined_rows:
        print("No observations could be joined to settled outcomes yet.")
        print("Wait for a game to reach status='final' and re-run.")
        return

    print(f"Observations joined to outcomes: {len(joined_rows)}")
    games = {r["game"]["id"] for r in joined_rows}
    print(f"Distinct games covered: {len(games)}")

    # Group into 10 fair_p deciles and compare to empirical hit rate.
    deciles: list[list[dict]] = [[] for _ in range(10)]
    for r in joined_rows:
        p = r.get("fair_p") or 0.0
        idx = min(9, max(0, int(p * 10)))
        deciles[idx].append(r)

    print()
    print(f"{'fair_p decile':>15} {'n':>6} {'mean fair_p':>12} {'empirical':>12} {'residual':>10}")
    for i, group in enumerate(deciles):
        if not group:
            continue
        mean_fair = statistics.mean(r["fair_p"] for r in group)
        empirical = sum(1 for r in group if r["in_bucket"]) / len(group)
        residual = empirical - mean_fair
        print(
            f"{i*0.1:.1f}-{(i+1)*0.1:.1f}".rjust(15)
            + f" {len(group):>6} {mean_fair:>12.3f} {empirical:>12.3f} {residual:>+10.3f}"
        )

    mse = statistics.mean(
        ((r["fair_p"]) - (1.0 if r["in_bucket"] else 0.0)) ** 2
        for r in joined_rows
    )
    print(f"\nBrier score (lower = better calibrated): {mse:.4f}")
    print("Random baseline (no skill, mean ~0.10): ~0.09 for typical bucket frequencies.")

    # Sigma-residual diagnostic: are predictions systematically over/under?
    overshoot = sum(
        max(0.0, r["fair_p"] - (1.0 if r["in_bucket"] else 0.0)) for r in joined_rows
    )
    undershoot = sum(
        max(0.0, (1.0 if r["in_bucket"] else 0.0) - r["fair_p"]) for r in joined_rows
    )
    if overshoot > undershoot * 1.1:
        print("\nHint: model probabilities are systematically too HIGH.")
        print("  Try increasing sigma_per_min (wider distribution -> lower bucket P).")
    elif undershoot > overshoot * 1.1:
        print("\nHint: model probabilities are systematically too LOW.")
        print("  Try decreasing sigma_per_min (tighter distribution -> higher bucket P).")
    else:
        print("\nProbabilities look balanced — sigma_per_min in the right range.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path, help="totals_observations.jsonl path")
    args = ap.parse_args()
    if not args.path.exists():
        print(f"No observations file at {args.path}", file=sys.stderr)
        return 1
    rows = load_observations(args.path)
    if not rows:
        print("Observations file is empty.")
        return 0
    finals = derive_final_totals(rows)
    if not finals:
        print("No game_ids found — observation log may be malformed.")
        return 1
    joined_rows = joined(rows, finals)
    report_calibration(joined_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
