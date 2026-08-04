"""
Numba-jitted hot loops for the volatility-structure subpackage.

Only inherently-recursive or hard-to-vectorise routines live here. Anything
that maps cleanly to a windowed numpy/polars expression stays in the
respective public module.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def rolling_rank_kernel(x: np.ndarray, window: int, min_valid: int) -> np.ndarray:
    """
    Trailing percentile rank of each observation within its own window.

    The current value is excluded from its own reference set, so the result is
    the fraction of the *other* observations in the window that it exceeds and
    a fresh all-time high ranks 1.0 rather than ``(w-1)/w``. NaNs are skipped
    rather than propagated: a gap in a vol index should not blank a full window
    of ranks.

    A sorted-window structure would be O(n log w) instead of O(n·w), but daily
    vol series with w ≈ 252 are small enough that the flat scan wins on
    constant factors and stays nopython-compilable without object mode.
    """
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        cur = x[i]
        if np.isnan(cur):
            continue
        below = 0
        valid = 0
        for j in range(i - window + 1, i + 1):
            v = x[j]
            if np.isnan(v):
                continue
            valid += 1
            if v < cur:
                below += 1
        if valid >= min_valid and valid > 1:
            out[i] = below / (valid - 1)
    return out


@njit(cache=True)
def forward_realized_vol_kernel(returns: np.ndarray, horizon: int, periods: float) -> np.ndarray:
    """
    Annualised realized volatility over the ``horizon`` bars *following* each
    index — i.e. ``returns[i+1 : i+1+horizon]``.

    Deliberately forward-looking; used only to compute the ex-post variance risk
    premium for research. The tail where a full horizon is unavailable is NaN.
    """
    n = returns.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    scale = np.sqrt(periods)
    for i in range(n):
        end = i + 1 + horizon
        if end > n:
            break
        s = 0.0
        m = 0
        for j in range(i + 1, end):
            r = returns[j]
            if np.isnan(r):
                continue
            s += r * r
            m += 1
        if m > 1:
            out[i] = np.sqrt(s / m) * scale
    return out
