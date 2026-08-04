"""
Variance risk premium — the gap between what implied volatility charged and
what the underlying actually delivered.

Implied volatility is a risk-neutral expectation and sits persistently above
subsequent realized volatility; harvesting that wedge is the economic engine
behind short-vol strategies, and its compression is one of the better warnings
that the market has stopped paying for protection.

Two versions are provided, and the distinction between them is the whole point
of this module:

* :func:`ex_ante_vrp` compares implied volatility at ``t`` with realized
  volatility over the window *ending* at ``t``. Every input is known at ``t``,
  so this is the only form admissible as a backtest feature.
* :func:`ex_post_vrp` compares implied volatility at ``t`` with realized
  volatility over the window *starting* at ``t`` — the academically standard
  measurement, and the one that answers "was vol expensive?". It is explicitly
  forward-looking. Its :class:`~qufin.volatility._types.VRPResult` carries
  ``forward_looking=True``, and
  :func:`qufin.volatility.features.vol_structure_features` refuses to embed it.

Mixing the two up produces a backtest with a superb Sharpe ratio and no
tradeable content, because the ex-post series encodes the future realized
volatility it was built from.
"""

from __future__ import annotations

import numpy as np

from ._kernels import forward_realized_vol_kernel
from ._types import VRPResult, check_lengths, to_numpy_1d


def log_returns(close: object) -> np.ndarray:
    """Log returns padded with a leading NaN so the result aligns with ``close``."""
    c = to_numpy_1d(close)
    if c.shape[0] < 2:
        raise ValueError("need at least 2 prices")
    out = np.full(c.shape[0], np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.diff(np.log(np.where(c > 0.0, c, np.nan)))
    return out


def trailing_realized_vol(
    close: object,
    *,
    window: int = 21,
    periods: float = 252.0,
) -> np.ndarray:
    """
    Annualised realized volatility over the ``window`` bars ending at each index.

    Uses the zero-mean root-mean-square convention (``√(Σr²/n)``) rather than a
    sample standard deviation, matching
    :func:`qufin.timeseries.realized.realized_volatility` and the construction
    of the implied indices this is compared against.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    r = log_returns(close)
    n = r.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    sq = r * r
    windows = np.lib.stride_tricks.sliding_window_view(sq, window)
    with np.errstate(invalid="ignore"):
        mean_sq = np.nanmean(windows, axis=1)
    out[window - 1 :] = np.sqrt(mean_sq) * np.sqrt(periods)
    return out


def forward_realized_vol(
    close: object,
    *,
    horizon: int = 21,
    periods: float = 252.0,
) -> np.ndarray:
    """
    Annualised realized volatility over the ``horizon`` bars *following* each
    index.

    Forward-looking by construction — research and labelling only. The final
    ``horizon`` entries are NaN because the window runs past the data.
    """
    if horizon < 2:
        raise ValueError(f"horizon must be >= 2, got {horizon}")
    r = log_returns(close)
    return forward_realized_vol_kernel(r, horizon, periods)


def variance_risk_premium(
    implied: object,
    realized: object,
    *,
    in_variance: bool = True,
    implied_scale: float = 100.0,
    realized_scale: float = 1.0,
    forward_looking: bool = False,
) -> VRPResult:
    """
    Premium of implied over realized volatility, pointwise.

    ``implied_scale`` / ``realized_scale`` divide their inputs into decimal
    units before differencing. The defaults suit an index quoted in points
    (``VIX = 18.5``) against a realized series already in decimals (``0.15``),
    which is what :func:`trailing_realized_vol` returns.

    With ``in_variance`` (the default) the premium is ``σ_i² − σ_r²``, which is
    the quantity a variance swap actually pays; set it False for the more
    readable vol-point difference.

    ``forward_looking`` only labels the result — set it when ``realized`` was
    measured after each implied observation, so downstream code can refuse to
    treat the series as a feature.
    """
    if implied_scale <= 0.0 or realized_scale <= 0.0:
        raise ValueError("scales must be positive")
    iv = to_numpy_1d(implied) / implied_scale
    rv = to_numpy_1d(realized) / realized_scale
    check_lengths(iv, rv)

    premium = (iv * iv - rv * rv) if in_variance else (iv - rv)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rv > 0.0, iv / rv, np.nan)
    return VRPResult(
        implied=iv,
        realized=rv,
        premium=premium,
        ratio=np.asarray(ratio, dtype=np.float64),
        forward_looking=forward_looking,
        in_variance=in_variance,
    )


def ex_ante_vrp(
    implied: object,
    close: object,
    *,
    window: int = 21,
    periods: float = 252.0,
    in_variance: bool = True,
    implied_scale: float = 100.0,
) -> VRPResult:
    """
    Tradeable variance risk premium: implied volatility at ``t`` against
    realized volatility over the ``window`` bars ending at ``t``.

    Every input is observable at ``t``. ``window=21`` pairs a one-month realized
    estimate with a 30-day implied index.
    """
    iv = to_numpy_1d(implied)
    c = to_numpy_1d(close)
    check_lengths(iv, c)
    rv = trailing_realized_vol(c, window=window, periods=periods)
    return variance_risk_premium(
        iv,
        rv,
        in_variance=in_variance,
        implied_scale=implied_scale,
        forward_looking=False,
    )


def ex_post_vrp(
    implied: object,
    close: object,
    *,
    horizon: int = 21,
    periods: float = 252.0,
    in_variance: bool = True,
    implied_scale: float = 100.0,
) -> VRPResult:
    """
    Research variance risk premium: implied volatility at ``t`` against
    realized volatility over the ``horizon`` bars *after* ``t``.

    This is the correct way to measure whether volatility was expensive, and an
    incorrect way to build a signal — the result is flagged
    ``forward_looking=True`` for that reason. Use it to study the premium and to
    label training targets, never as an input feature.
    """
    iv = to_numpy_1d(implied)
    c = to_numpy_1d(close)
    check_lengths(iv, c)
    rv = forward_realized_vol(c, horizon=horizon, periods=periods)
    return variance_risk_premium(
        iv,
        rv,
        in_variance=in_variance,
        implied_scale=implied_scale,
        forward_looking=True,
    )


__all__ = [
    "ex_ante_vrp",
    "ex_post_vrp",
    "forward_realized_vol",
    "log_returns",
    "trailing_realized_vol",
    "variance_risk_premium",
]
