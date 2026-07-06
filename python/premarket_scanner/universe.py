"""Sector ETF universe, fallback symbols, and watchlist section mappings."""

from __future__ import annotations

from pathlib import Path

WATCHLIST_PATH = Path(__file__).resolve().parent / "microcaps_watchlist.txt"

# Primary sector ETF proxies (~14 sector ETFs including Biotech/XBI).
SECTOR_ETFS: dict[str, list[str]] = {
    "Technology": ["XLK"],
    "Semiconductors": ["SMH"],
    "Software": ["IGV"],
    "Health Care": ["XLV"],
    "Biotech": ["XBI"],
    "Financials": ["XLF"],
    "Energy": ["XLE"],
    "Industrials": ["XLI"],
    "Consumer Staples": ["XLP"],
    "Consumer Discretionary": ["XLY"],
    "Utilities": ["XLU"],
    "Materials": ["XLB"],
    "Real Estate": ["XLRE"],
    "Communication Services": ["XLC"],
}

# Representative symbols used when ETF quotes are unavailable.
FALLBACK_SECTORS: dict[str, list[str]] = {
    "Technology": ["AAPL", "MSFT", "NVDA"],
    "Semiconductors": ["NVDA", "AMD", "AVGO"],
    "Software": ["CRM", "ADBE", "NOW"],
    "Health Care": ["UNH", "LLY", "JNJ"],
    "Biotech": ["PTGX", "VKTX", "MDGL", "RVMD", "AMGN", "REGN"],
    "Financials": ["JPM", "BAC", "WFC"],
    "Energy": ["XOM", "CVX", "COP"],
    "Industrials": ["CAT", "GE", "RTX"],
    "Consumer Staples": ["PG", "KO", "PEP"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD"],
    "Utilities": ["NEE", "DUK", "SO"],
    "Materials": ["LIN", "APD", "SHW"],
    "Real Estate": ["PLD", "AMT", "EQIX"],
    "Communication Services": ["GOOGL", "META", "NFLX"],
}

# Watchlist section headers -> canonical sector name.
_WL_SECTION_TO_SECTOR: dict[str, str] = {
    "TECH": "Technology",
    "SEMIS": "Semiconductors",
    "SOFTWARE": "Software",
    "HEALTH CARE": "Health Care",
    "BIOTECH & PHARMA": "Biotech",
    "FINANCIALS": "Financials",
    "ENERGY": "Energy",
    "INDUSTRIALS": "Industrials",
    "CONSUMER STAPLES": "Consumer Staples",
    "CONSUMER DISCRETIONARY": "Consumer Discretionary",
    "UTILITIES": "Utilities",
    "MATERIALS": "Materials",
    "REAL ESTATE": "Real Estate",
    "COMMUNICATION": "Communication Services",
}


def section_to_sector(section: str) -> str | None:
    """Map a watchlist section label to a sector name."""
    key = section.strip().upper().strip("#").strip()
    return _WL_SECTION_TO_SECTOR.get(key)


def load_watchlist_symbols() -> dict[str, list[str]]:
    """Parse microcaps_watchlist.txt into sector -> symbols."""
    if not WATCHLIST_PATH.exists():
        return {}

    by_sector: dict[str, list[str]] = {}
    current_section: str | None = None

    for raw_line in WATCHLIST_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") and not line.startswith("###"):
            continue
        if line.startswith("###") and line.endswith("###"):
            section = line.strip("#").strip()
            current_section = section_to_sector(section) or section
            by_sector.setdefault(current_sector, [])
            continue
        if current_section is None:
            continue
        symbol = line.split()[0].upper()
        if symbol.isalpha() and 1 <= len(symbol) <= 5:
            by_sector.setdefault(current_sector, []).append(symbol)

    return by_sector
