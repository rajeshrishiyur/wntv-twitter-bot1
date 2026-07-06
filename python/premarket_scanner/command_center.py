#!/usr/bin/env python3
"""Premarket command center orchestration."""

from __future__ import annotations

# Sector heat dashboard tracks ~14 sector ETFs (including Biotech/XBI).

from pathlib import Path

from universe import SECTOR_ETFS


def sector_etf_count() -> int:
    return len(SECTOR_ETFS)


def main() -> None:
    print(f"Monitoring {sector_etf_count()} sector ETFs")


if __name__ == "__main__":
    main()
