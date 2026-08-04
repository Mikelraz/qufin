"""Strategy protocol and adapters."""

from __future__ import annotations

from .adapters import FlatPatternReversalAdapter, MeanReversionAdapter
from .base import Strategy, StrategyBase, StrategyContext

__all__ = [
    "FlatPatternReversalAdapter",
    "MeanReversionAdapter",
    "Strategy",
    "StrategyBase",
    "StrategyContext",
]
