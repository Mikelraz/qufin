"""
Vendor loaders for volatility indices, kept separate from the analytics that
consume them.

    yfinance    Cboe volatility index history (^VIX, ^VIX3M, ^VVIX, …)
"""

from __future__ import annotations

from .yfinance import (
    DEFAULT_VIX_COMPLEX,
    VOL_OF_VOL,
    load_vol_complex,
    load_vol_index,
)

__all__ = [
    "DEFAULT_VIX_COMPLEX",
    "VOL_OF_VOL",
    "load_vol_complex",
    "load_vol_index",
]
