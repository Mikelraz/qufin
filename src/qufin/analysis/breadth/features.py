"""
Local linear trend decomposition of the breadth log ratio.

The observation is ``X_t = log(RSP_t / SPY_t)``.  The state is ``[level, slope]``:

    level_t = level_{t-1} + slope_{t-1} + w^L_t     w^L ~ N(0, q_level)
    slope_t = slope_{t-1}              + w^S_t      w^S ~ N(0, q_slope)
    X_t     = level_t                  + v_t        v   ~ N(0, r_obs)

with a diffuse initialisation so the first observations, rather than an
arbitrary prior, fix the level.

Only the **filtered** state is ever returned.  The RTS smoother in
:mod:`qufin.timeseries.kalman` gives a visibly nicer level — and every estimate
it produces at ``t`` conditions on data through ``T``.  Backtesting on a
smoothed level does not produce a slightly optimistic result, it produces a
fabricated one, and the failure is silent because the equity curve looks
plausible.  :func:`assert_filtered_is_causal` exists to make that mistake
impossible to reintroduce unnoticed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ...timeseries.kalman import KalmanFilter
from ._kernels import ewma_scale_kernel
from ._types import KalmanConfig

__all__ = [
    "TrendState",
    "assert_filtered_is_causal",
    "ewma_scale",
    "local_linear_trend",
]


@dataclass(slots=True, frozen=True)
class TrendState:
    """
    Filtered local-linear-trend decomposition, all arrays shape ``(T,)``.

    Attributes
    ----------
    level       Filtered level ``E[level_t | X_1..X_t]``.
    slope       Filtered slope, in log-ratio units per bar.
    residual    ``X_t - level_t`` — how far the ratio sits above its own local
                level *after* the filter has seen ``X_t``.  This is the stretch
                the strategy trades.
    innovation  ``X_t - E[X_t | X_1..X_{t-1}]`` — the one-step prediction error.
                Kept as a diagnostic: a correctly specified filter leaves it
                serially uncorrelated, so autocorrelation here means the level
                is mistuned.
    sigma       Causal EWMA standard deviation of ``residual``.  Scaling the
                residual by its *own* dispersion is what makes ``z`` a stretch
                in the ordinary sense — "1.5σ" then means 1.5 of this series'
                typical deviations, and the gate threshold is interpretable
                without knowing the filter's gain.  Normalising by the
                innovation scale instead would shrink every ``z`` by the factor
                ``1 - K`` and silently retune the gate whenever ``q_level`` or
                ``r_obs`` changed.  NaN during the warm-up.
    z           Stretch ``residual_t / sigma_t``.  NaN during the warm-up.
    """

    level: NDArray[np.float64]
    slope: NDArray[np.float64]
    residual: NDArray[np.float64]
    innovation: NDArray[np.float64]
    sigma: NDArray[np.float64]
    z: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.level.shape[0])


def _build_filter(config: KalmanConfig, x0: float) -> KalmanFilter:
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([config.q_level, config.q_slope])
    R = np.array([[config.r_obs]])
    # Diffuse init: the level prior is centred on the first observation with a
    # variance large enough that it is immediately overwritten by the data.
    P0 = np.diag([config.diffuse_var, config.diffuse_var])
    return KalmanFilter(F=F, H=H, Q=Q, R=R, x0=np.array([x0, 0.0]), P0=P0)


def ewma_scale(x: NDArray[np.float64], *, halflife: int, min_periods: int) -> NDArray[np.float64]:
    """
    Causal EWMA standard deviation of ``x``.

    ``out[t]`` uses ``x[0..t]`` inclusive and nothing else.  Including ``x[t]``
    is legitimate — it is known at ``t`` — and matters here because the scale
    must react to a volatility jump on the day it happens, not a day later.

    The first ``min_periods - 1`` entries are NaN: an EWMA seeded from two
    observations is not a variance estimate, and letting it through produces
    enormous spurious ``z`` values at the start of every walk-forward fold.
    """
    if halflife < 1:
        raise ValueError("halflife must be >= 1")
    if min_periods < 1:
        raise ValueError("min_periods must be >= 1")
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if arr.shape[0] == 0:
        return np.empty(0)
    return ewma_scale_kernel(arr, 0.5 ** (1.0 / halflife), min_periods)


def local_linear_trend(x: NDArray[np.float64], config: KalmanConfig) -> TrendState:
    """
    Run the local linear trend filter over ``x`` and derive the stretch ``z``.

    Parameters
    ----------
    x       Log-ratio series, shape ``(T,)``.  Must be finite.
    config  Filter hyperparameters.

    Returns
    -------
    TrendState
        Filtered states only — see the module docstring.
    """
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if arr.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("need at least 2 observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input contains non-finite values")

    kf = _build_filter(config, float(arr[0]))
    result = kf.filter(arr)

    level = result.states[:, 0].copy()
    slope = result.states[:, 1].copy()
    innovation = result.innovations[:, 0].copy()
    residual = arr - level

    sigma = ewma_scale(
        residual, halflife=config.sigma_halflife, min_periods=config.sigma_min_periods
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(sigma > 0.0, residual / sigma, np.nan)

    return TrendState(
        level=level,
        slope=slope,
        residual=residual,
        innovation=innovation,
        sigma=sigma,
        z=z,
    )


def assert_filtered_is_causal(
    x: NDArray[np.float64],
    config: KalmanConfig,
    *,
    checkpoints: int = 8,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    """
    Verify that the filtered state at ``t`` is a function of ``x[:t+1]`` alone.

    Re-runs the filter on truncated prefixes and compares the last element of
    each prefix run to the corresponding element of the full-sample run.  A
    smoothed state fails this immediately; so does any accidental use of a
    non-causal scale estimator, a centred rolling window, or a lookahead shift.

    Raises
    ------
    AssertionError
        If any checkpoint disagrees.
    """
    full = local_linear_trend(x, config)
    n = x.shape[0]
    lo = max(config.sigma_min_periods + 1, 2)
    if n <= lo:
        raise ValueError("series is too short to check causality at any checkpoint")

    for t in np.linspace(lo, n - 1, num=checkpoints, dtype=int):
        prefix = local_linear_trend(x[: t + 1], config)
        for name in ("level", "slope", "residual", "innovation", "sigma", "z"):
            got = float(getattr(prefix, name)[-1])
            want = float(getattr(full, name)[t])
            if math.isnan(got) and math.isnan(want):
                continue
            if not math.isclose(got, want, rel_tol=rtol, abs_tol=atol):
                raise AssertionError(
                    f"look-ahead detected in {name!r} at t={int(t)}: "
                    f"prefix={got!r} vs full-sample={want!r}"
                )
