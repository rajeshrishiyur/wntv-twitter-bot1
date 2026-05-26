"""Trading signal types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class SignalType(str, Enum):
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    EXIT = "EXIT"
    SCALE_OUT = "SCALE_OUT"  # partial exit — sell a fraction, keep the runner
    WATCH = "WATCH"


@dataclass
class Signal:
    signal_type: SignalType
    ticker: str
    side: str  # yes | no
    price: float
    reason: str
    pattern_type: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"{self.signal_type.value} {self.ticker} ({self.side}) @ {self.price:.4f} "
            f"[{self.pattern_type or 'n/a'}] — {self.reason}"
        )
