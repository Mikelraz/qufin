"""
Volatility targeting and fractional Kelly on the spread.

The spread runs at roughly 4–6% annualised vol.  Sized 1:1 against a signal in
``[-1, 1]``, its P&L is a rounding error next to the estimation noise, and any
Sharpe computed on it is measuring the sizing rule's failure rather than the
signal's quality.  So the position is

    w_t = clip(s_t * vol_target_t / sigma_t, ±max_leverage)

with three deliberate properties:

**The vol estimate is on the spread, not the legs.**  RSP and SPY each run at
~18% vol and are ~95% correlated; combining leg vols would size the book off a
number an order of magnitude too large.  ``sigma_t`` is a causal EWMA of the
realised *spread* return.

**Kelly uses out-of-sample estimates only.**  For a continuous bet the
Kelly-optimal portfolio volatility equals the strategy's Sharpe ratio, so a
quarter-Kelly sleeve targets ``0.25 × SR``.  ``SR`` here is the expanding Sharpe
of the strategy's own realised returns through ``t-1`` — never the full-sample
Sharpe, which would size the book large in exactly the periods the strategy is
about to do well and is the single most common way a Kelly overlay manufactures
a backtest.  The recursion (sizing depends on returns depends on sizing) is
broken by computing the Sharpe from the *unlevered* signal return series, which
is scale-invariant and therefore identical for any leverage path.

**A no-trade band separates opinion from action.**  ``s_t`` inherits the
filters' noise; without a band the book rebalances a few basis points every day
and pays the spread for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._kernels import rebalance_band_kernel
from ._types import TRADING_DAYS, SizingConfig

__all__ = ["SizedPositions", "expanding_oos_sharpe", "size_positions", "spread_returns"]


@dataclass(slots=True, frozen=True)
class SizedPositions:
    """
    Sizing output, all arrays shape ``(T,)`` and aligned to the price index.

    Attributes
    ----------
    target       Desired gross exposure at the close of bar ``t``.
    held         Exposure after the no-trade band, i.e. what is actually on the
                 book at the close of ``t``.
    exposure     ``held`` lagged one bar — the position in force *during* bar
                 ``t``, and the only one that may multiply ``t``'s return.
    sigma        Causal annualised spread-vol estimate used for the scaling.
    vol_target   Fractional-Kelly volatility target in force at ``t``.
    turnover     ``|Δexposure|`` per bar.
    """

    target: NDArray[np.float64]
    held: NDArray[np.float64]
    exposure: NDArray[np.float64]
    sigma: NDArray[np.float64]
    vol_target: NDArray[np.float64]
    turnover: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.target.shape[0])


def spread_returns(
    breadth: NDArray[np.float64], benchmark: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Simple return of a dollar-neutral long-breadth / short-benchmark spread.

    ``r_t = breadth_t/breadth_{t-1} - benchmark_t/benchmark_{t-1}``, with
    ``r_0 = 0``.  Simple rather than log returns because the two legs are held
    in equal dollar amounts and their P&L adds arithmetically; differencing log
    prices would silently assume continuous rebalancing of the ratio.
    """
    b = np.asarray(breadth, dtype=np.float64)
    c = np.asarray(benchmark, dtype=np.float64)
    if b.shape != c.shape:
        raise ValueError("legs must have the same length")
    out = np.zeros(b.shape[0])
    out[1:] = b[1:] / b[:-1] - c[1:] / c[:-1]
    return out


def _causal_ewma_vol(
    returns: NDArray[np.float64], *, halflife: int, min_periods: int
) -> NDArray[np.float64]:
    from .features import ewma_scale

    return ewma_scale(returns, halflife=halflife, min_periods=min_periods) * np.sqrt(TRADING_DAYS)


def expanding_oos_sharpe(
    returns: NDArray[np.float64], *, warmup: int, prior: float
) -> NDArray[np.float64]:
    """
    Expanding-window Sharpe using strictly past returns.

    ``out[t]`` is computed from ``returns[:t]`` — the bar ``t`` return is
    excluded, because at the moment the position for ``t`` is set it has not
    happened yet.  Before ``warmup`` observations exist, ``prior`` stands in.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = r.shape[0]
    out = np.full(n, prior)
    if n == 0:
        return out

    clean = np.where(np.isfinite(r), r, 0.0)
    counts = np.cumsum(np.isfinite(r).astype(np.float64))
    csum = np.cumsum(clean)
    csum2 = np.cumsum(clean * clean)

    # Shift by one so index t sees only [0, t).
    k = np.concatenate([[0.0], counts[:-1]])
    s1 = np.concatenate([[0.0], csum[:-1]])
    s2 = np.concatenate([[0.0], csum2[:-1]])

    usable = k >= warmup
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(usable, s1 / np.maximum(k, 1.0), 0.0)
        var = np.where(usable, s2 / np.maximum(k, 1.0) - mean * mean, 0.0)
        sd = np.sqrt(np.maximum(var, 0.0))
        sharpe = np.where(sd > 0.0, mean / sd * np.sqrt(TRADING_DAYS), 0.0)

    out[usable] = sharpe[usable]
    return out


def size_positions(
    signal: NDArray[np.float64],
    spread_ret: NDArray[np.float64],
    config: SizingConfig,
) -> SizedPositions:
    """
    Turn a signal in ``[-1, 1]`` into a traded exposure path.

    Parameters
    ----------
    signal      Combined signal, shape ``(T,)``.
    spread_ret  Realised spread returns, same shape, aligned so that
                ``spread_ret[t]`` is the return *of* bar ``t``.
    config      Vol target, Kelly fraction, band and leverage cap.

    Returns
    -------
    SizedPositions

    Notes
    -----
    ``sigma_t`` is the EWMA vol through bar ``t`` inclusive, which is known at
    the close of ``t`` and therefore legitimate for setting the position that
    will be held over ``t+1``.  ``exposure`` applies that lag explicitly rather
    than leaving it to the caller — the single most common way a spread backtest
    acquires look-ahead is by multiplying ``held[t]`` into ``spread_ret[t]``.
    """
    s = np.asarray(signal, dtype=np.float64)
    r = np.asarray(spread_ret, dtype=np.float64)
    if s.shape != r.shape:
        raise ValueError(f"signal {s.shape} and spread_ret {r.shape} must match")

    sigma = _causal_ewma_vol(r, halflife=config.vol_halflife, min_periods=config.vol_min_periods)
    sigma = np.where(np.isfinite(sigma), np.maximum(sigma, config.vol_floor), np.nan)

    # Unlevered signal returns: scale-invariant, so their Sharpe equals the
    # levered strategy's and the sizing recursion never closes on itself.
    unlevered = np.concatenate([[0.0], s[:-1] * r[1:]])
    sharpe = expanding_oos_sharpe(unlevered, warmup=config.kelly_warmup, prior=config.prior_sharpe)
    vol_target = np.clip(config.kelly_fraction * sharpe, 0.0, config.max_vol_target)

    with np.errstate(invalid="ignore", divide="ignore"):
        target = np.clip(s * vol_target / sigma, -config.max_leverage, config.max_leverage)
    target = np.where(np.isfinite(target), target, np.nan)

    held = rebalance_band_kernel(np.ascontiguousarray(target), float(config.rebalance_band))
    exposure = np.concatenate([[0.0], held[:-1]])
    turnover = np.abs(np.diff(exposure, prepend=0.0))

    return SizedPositions(
        target=target,
        held=held,
        exposure=exposure,
        sigma=sigma,
        vol_target=vol_target,
        turnover=turnover,
    )
