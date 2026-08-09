"""
Numba kernels shared across :mod:`qufin.analysis`.

Only inherently-sequential routines live here.  The triple-barrier label depends
on a first-touch scan that terminates at different offsets for every
observation, so there is no windowed polars/numpy expression for it.
"""

from __future__ import annotations

import numpy as np
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray


@njit(cache=True)  # type: ignore[misc]
def triple_barrier_kernel(
    log_prices: NDArray[np.float64],
    upper: NDArray[np.float64],
    lower: NDArray[np.float64],
    horizon: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """
    First-touch labelling of forward log returns against per-observation barriers.

    Walks forward from each ``t`` until the cumulative log return breaches
    ``upper[t]`` (label ``+1``), breaches ``-lower[t]`` (label ``-1``), or
    ``horizon`` bars elapse (label ``0`` — the vertical barrier).

    Returns
    -------
    (labels, touch_offsets, realised)
        ``touch_offsets`` is the number of bars until the touch; ``realised`` is
        the log return at the touch.  Observations with no forward window are
        labelled ``0`` with an offset of ``-1`` and a NaN return.
    """
    n = log_prices.shape[0]
    labels = np.zeros(n, dtype=np.int64)
    offsets = np.full(n, -1, dtype=np.int64)
    realised = np.full(n, np.nan)

    for t in range(n):
        if t + 1 >= n or not np.isfinite(upper[t]) or not np.isfinite(lower[t]):
            continue
        stop = min(t + horizon, n - 1)
        base = log_prices[t]
        hit = 0
        touched = stop
        value = log_prices[stop] - base
        for s in range(t + 1, stop + 1):
            move = log_prices[s] - base
            if move >= upper[t]:
                hit = 1
                touched = s
                value = move
                break
            if move <= -lower[t]:
                hit = -1
                touched = s
                value = move
                break
        labels[t] = hit
        offsets[t] = touched - t
        realised[t] = value
    return labels, offsets, realised
