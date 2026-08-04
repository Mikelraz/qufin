"""
Cboe volatility index history via yfinance.

Availability notes
------------------
* ``^VIX``, ``^VIX3M`` (formerly VXV) and ``^VIX9D`` have long, dependable
  histories; ``^VIX6M`` is usually available too.
* ``^VIX1D`` was only published from 2023 and yfinance coverage is patchy — it
  is deliberately absent from :data:`DEFAULT_VIX_COMPLEX`. Request it
  explicitly if you want it, and expect a short series.
* ``^VVIX`` is vol-of-vol, not a point on the vol term structure; it is exposed
  as :data:`VOL_OF_VOL` and excluded from curve construction.
* Index levels are quoted in points and have no dividends or splits, so bars
  are fetched unadjusted.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

import polars as pl

from ...data.vendors.yfinance import load_ohlc

#: Tenor points fetched by default, ascending in maturity.
DEFAULT_VIX_COMPLEX: tuple[str, ...] = ("^VIX9D", "^VIX", "^VIX3M", "^VIX6M")

#: Vol-of-vol index — a level, not a tenor.
VOL_OF_VOL = "^VVIX"


def load_vol_index(
    symbol: str = "^VIX",
    *,
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    period: str | None = None,
) -> pl.DataFrame:
    """
    Daily closes for one volatility index as a ``timestamp`` / ``<symbol>`` frame.

    Either ``period`` (e.g. ``'10y'``) or an explicit ``start``/``end`` pair must
    be supplied.
    """
    if period is None and start is None:
        raise ValueError("supply either period or start/end")
    bars = load_ohlc(symbol, start=start, end=end, period=period, auto_adjust=False)
    return bars.data.select(
        pl.col("timestamp"),
        pl.col("close").alias(symbol),
    )


def load_vol_complex(
    symbols: Sequence[str] = DEFAULT_VIX_COMPLEX,
    *,
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    period: str | None = None,
    how: Literal["inner", "full"] = "inner",
) -> pl.DataFrame:
    """
    Fetch several volatility indices and align them on ``timestamp``.

    ``how='inner'`` (the default) keeps only dates present in every series, so
    every row is a complete curve — which is what
    :func:`qufin.volatility.curve_panel` and :func:`qufin.volatility.curve_pca`
    need. ``'full'`` keeps the union and leaves nulls where a series was
    missing; useful when the point of the pull is the long history of ``^VIX``
    itself.

    Sorted ascending by timestamp on return.
    """
    if not symbols:
        raise ValueError("at least one symbol is required")
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"duplicate symbols: {symbols}")

    frame: pl.DataFrame | None = None
    for sym in symbols:
        part = load_vol_index(sym, start=start, end=end, period=period)
        frame = part if frame is None else frame.join(part, on="timestamp", how=how)
    assert frame is not None
    return frame.sort("timestamp")


__all__ = [
    "DEFAULT_VIX_COMPLEX",
    "VOL_OF_VOL",
    "load_vol_complex",
    "load_vol_index",
]
