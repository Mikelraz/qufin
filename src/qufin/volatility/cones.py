"""
Volatility cones — the historical distribution of realized volatility at
several estimation horizons.

The cone is the standard way to answer "is volatility high?" without fixing an
arbitrary lookback. Short-horizon realized vol is far more dispersed than
long-horizon realized vol, so a 5-day reading of 25% and a 252-day reading of
25% sit in completely different places in their own distributions. Plotting the
quantiles against horizon produces the characteristic funnel that gives the tool
its name, narrowing as the horizon lengthens.

Comparing an implied term structure against the realized cone at matching
tenors is the cleanest high-level read on whether options are rich or cheap
across the curve, rather than at a single point.
"""

from __future__ import annotations

import numpy as np

from ._types import VolConeResult, to_numpy_1d
from .vrp import trailing_realized_vol

DEFAULT_HORIZONS: tuple[int, ...] = (5, 10, 21, 63, 126, 252)
DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)


def volatility_cone(
    close: object,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    periods: float = 252.0,
) -> VolConeResult:
    """
    Realized-volatility quantiles by estimation horizon, with the latest reading
    ranked inside each.

    Every horizon is estimated from overlapping windows, so the quantiles are
    computed from serially dependent samples. That is the conventional
    construction and it is fine for describing the distribution, but it means
    the effective sample size is far below the number of rows — do not attach
    confidence intervals to these quantiles without accounting for the overlap.

    Raises if ``close`` is too short to fill the longest horizon.
    """
    c = to_numpy_1d(close)
    if not horizons:
        raise ValueError("at least one horizon is required")
    h_arr = np.asarray(horizons, dtype=np.int64)
    if np.any(h_arr < 2):
        raise ValueError("horizons must all be >= 2")
    if np.any(np.diff(h_arr) <= 0):
        raise ValueError("horizons must be strictly ascending")
    q_arr = np.asarray(quantiles, dtype=np.float64)
    if np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("quantiles must lie in [0, 1]")
    if int(h_arr[-1]) >= c.shape[0]:
        raise ValueError(
            f"need more than {int(h_arr[-1])} prices for the longest horizon, got {c.shape[0]}"
        )

    grid = np.full((h_arr.shape[0], q_arr.shape[0]), np.nan, dtype=np.float64)
    current = np.full(h_arr.shape[0], np.nan, dtype=np.float64)
    rank = np.full(h_arr.shape[0], np.nan, dtype=np.float64)

    for i, h in enumerate(h_arr):
        rv = trailing_realized_vol(c, window=int(h), periods=periods)
        hist = rv[np.isfinite(rv)]
        if hist.shape[0] == 0:
            continue
        grid[i] = np.quantile(hist, q_arr)
        current[i] = hist[-1]
        if hist.shape[0] > 1:
            rank[i] = float(np.sum(hist[:-1] < hist[-1])) / (hist.shape[0] - 1)

    return VolConeResult(
        horizons=np.ascontiguousarray(h_arr.astype(np.float64)),
        quantiles=np.ascontiguousarray(q_arr),
        grid=grid,
        current=current,
        current_rank=rank,
    )


__all__ = ["DEFAULT_HORIZONS", "DEFAULT_QUANTILES", "volatility_cone"]
