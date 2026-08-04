"""
Volatility level regimes: where the current reading sits in its own history,
and whether the market is coiled or expanding.

A raw VIX print carries little information on its own — 20 is high in 2017 and
low in 2009. What matters is the reading's position within its trailing
distribution, and whether short-horizon dispersion is contracting relative to
long-horizon dispersion.

:func:`compression_score` formalises the "compression precedes expansion"
observation without any chart-pattern discretion: it is simply the ratio of a
fast dispersion estimate to a slow one. Note what it does and does not claim —
compression is a statement about the *present* dispersion of the series, and
while volatility is strongly mean-reverting and clustered (which is why the
measure is useful as a state variable), a low reading carries no direction. It
says the market is coiled, not which way it uncoils.
"""

from __future__ import annotations

import numpy as np

from ._kernels import rolling_rank_kernel
from ._types import VolRegime, VolRegimeResult, to_numpy_1d


def rolling_percentile(
    x: object,
    *,
    window: int = 252,
    min_valid: int = 20,
) -> np.ndarray:
    """
    Trailing percentile rank of each observation within its own window, in [0, 1].

    The current observation is excluded from its reference set, so a fresh
    high ranks exactly 1.0. Windows with fewer than ``min_valid`` non-NaN
    observations yield NaN.
    """
    arr = to_numpy_1d(x)
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if min_valid < 2:
        raise ValueError(f"min_valid must be >= 2, got {min_valid}")
    return rolling_rank_kernel(arr, window, min_valid)


def rolling_zscore(x: object, *, window: int = 252) -> np.ndarray:
    """
    Trailing z-score of each observation against its own window.

    Complements :func:`rolling_percentile`: the percentile is robust and
    bounded, the z-score keeps the magnitude of an outlier that the percentile
    saturates away at 1.0.
    """
    arr = to_numpy_1d(x)
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(arr, window)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(windows, axis=1)
        sd = np.nanstd(windows, axis=1, ddof=1)
        z = np.where(sd > 0.0, (arr[window - 1 :] - mu) / sd, np.nan)
    out[window - 1 :] = z
    return out


def compression_score(
    x: object,
    *,
    fast: int = 21,
    slow: int = 252,
) -> np.ndarray:
    """
    Fast dispersion divided by slow dispersion.

    Readings well below 1 mark a compressed market — recent variation in the
    volatility index is small relative to its own longer-run variation. Readings
    above 1 mark active expansion.

    Both legs end at the same bar, so the score is contemporaneous, not
    predictive; lag it before use as a feature.
    """
    arr = to_numpy_1d(x)
    if fast < 2:
        raise ValueError(f"fast must be >= 2, got {fast}")
    if slow <= fast:
        raise ValueError(f"slow ({slow}) must exceed fast ({fast})")
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < slow:
        return out

    fast_win = np.lib.stride_tricks.sliding_window_view(arr, fast)
    slow_win = np.lib.stride_tricks.sliding_window_view(arr, slow)
    with np.errstate(invalid="ignore"):
        fast_sd = np.nanstd(fast_win, axis=1, ddof=1)
        slow_sd = np.nanstd(slow_win, axis=1, ddof=1)
    # Both windows end at the same bar, so drop the fast leg's earlier head.
    fast_aligned = fast_sd[slow - fast :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(slow_sd > 0.0, fast_aligned / slow_sd, np.nan)
    out[slow - 1 :] = ratio
    return out


def classify_regime(
    percentile: object,
    *,
    thresholds: tuple[float, float, float] = (0.20, 0.80, 0.95),
) -> list[VolRegime]:
    """
    Map percentile ranks onto :class:`~qufin.volatility._types.VolRegime` bands.

    Defaults: below the 20th percentile is compressed, above the 95th is
    stressed, and the 80th–95th band is elevated. NaN ranks (warm-up) are
    reported as ``NORMAL`` — callers that need to distinguish "no data" from
    "unremarkable" should check the percentile array directly.
    """
    lo, hi, extreme = thresholds
    if not 0.0 <= lo < hi < extreme <= 1.0:
        raise ValueError(f"thresholds must be ascending within [0, 1], got {thresholds}")
    ranks = to_numpy_1d(percentile)
    states: list[VolRegime] = []
    for p in ranks:
        if not np.isfinite(p):
            states.append(VolRegime.NORMAL)
        elif p < lo:
            states.append(VolRegime.COMPRESSED)
        elif p < hi:
            states.append(VolRegime.NORMAL)
        elif p < extreme:
            states.append(VolRegime.ELEVATED)
        else:
            states.append(VolRegime.STRESSED)
    return states


def vol_regime(
    x: object,
    *,
    window: int = 252,
    fast: int = 21,
    min_valid: int = 20,
    thresholds: tuple[float, float, float] = (0.20, 0.80, 0.95),
) -> VolRegimeResult:
    """
    Percentile rank, regime label, and compression score for a volatility series.

    ``window`` doubles as the percentile lookback and the slow leg of the
    compression ratio, so one year of daily data gives the conventional
    252/21 pairing.
    """
    arr = to_numpy_1d(x)
    pct = rolling_percentile(arr, window=window, min_valid=min_valid)
    return VolRegimeResult(
        percentile=pct,
        state=classify_regime(pct, thresholds=thresholds),
        compression=compression_score(arr, fast=fast, slow=window),
        window=window,
    )


__all__ = [
    "classify_regime",
    "compression_score",
    "rolling_percentile",
    "rolling_zscore",
    "vol_regime",
]
