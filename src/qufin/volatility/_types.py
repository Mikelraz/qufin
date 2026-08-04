"""
Shared types and result containers for the volatility-structure subpackage.

Conventions
-----------
* **Units.** Volatility indices are handled in *index points* (``VIX = 18.5``
  means 18.5% annualised). Every function here is scale-consistent, so passing
  decimals (``0.185``) works too as long as it is done uniformly. Only
  :func:`~qufin.volatility.vrp.variance_risk_premium` cares, and it takes an
  explicit ``scale``.
* **Tenors** are expressed in *calendar* days and converted with a 365-day year,
  matching Cboe's own constant-maturity construction.
* Arrays are coerced to contiguous ``float64`` via :func:`to_numpy_1d`; rolling
  statistics pad their warm-up region with ``NaN`` so outputs match input length.
* Panels of curve levels are ``(n_obs, n_tenors)`` matrices with tenors in
  ascending order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np
import polars as pl

DAYS_PER_YEAR = 365.0

#: Cboe constant-maturity index tenors, in calendar days.
VIX_TENORS: dict[str, float] = {
    "^VIX1D": 1.0,
    "^VIX9D": 9.0,
    "^VIX": 30.0,
    "^VIX3M": 93.0,
    "^VIX6M": 186.0,
    "^VIX1Y": 365.0,
}


class CurveState(StrEnum):
    """Shape of the volatility term structure between two tenors."""

    CONTANGO = "contango"
    BACKWARDATION = "backwardation"
    FLAT = "flat"


class VolRegime(StrEnum):
    """Coarse volatility-level regime from a trailing percentile rank."""

    COMPRESSED = "compressed"
    NORMAL = "normal"
    ELEVATED = "elevated"
    STRESSED = "stressed"


def to_numpy_1d(x: Any) -> np.ndarray:
    """Coerce a 1-D array-like / polars Series to a contiguous float64 array."""
    match x:
        case np.ndarray():
            arr = x
        case pl.Series():
            arr = x.to_numpy()
        case _:
            arr = np.asarray(x)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D input, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def to_numpy_2d(x: Any) -> np.ndarray:
    """Coerce a 2-D array-like / polars DataFrame to a contiguous float64 matrix."""
    match x:
        case np.ndarray():
            arr = x
        case pl.DataFrame():
            arr = x.to_numpy()
        case _:
            arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D input, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def check_lengths(*arrays: np.ndarray) -> int:
    """Verify all arrays share a common length and return it."""
    if not arrays:
        raise ValueError("at least one array is required")
    n = arrays[0].shape[0]
    for a in arrays[1:]:
        if a.shape[0] != n:
            raise ValueError(f"length mismatch: {a.shape[0]} != {n}")
    return n


def check_tenors(tenors: np.ndarray) -> None:
    """Validate a tenor grid: positive, finite, and strictly ascending."""
    if tenors.shape[0] < 2:
        raise ValueError("need at least 2 tenors")
    if not np.all(np.isfinite(tenors)):
        raise ValueError("tenors must be finite")
    if np.any(tenors <= 0.0):
        raise ValueError("tenors must be positive (calendar days)")
    if np.any(np.diff(tenors) <= 0.0):
        raise ValueError("tenors must be strictly ascending")


@dataclass(slots=True, frozen=True)
class VolCurve:
    """
    A single-date snapshot of the volatility term structure.

    Attributes
    ----------
    tenors   Calendar days to maturity, strictly ascending.
    levels   Volatility index level at each tenor (index points).
    as_of    Snapshot timestamp (informational).
    symbol   Underlying identifier (informational).
    """

    tenors: np.ndarray
    levels: np.ndarray
    as_of: datetime | None = None
    symbol: str = ""

    def __post_init__(self) -> None:
        check_lengths(self.tenors, self.levels)
        check_tenors(self.tenors)

    def interpolate(self, days: float, *, in_variance: bool = True) -> float:
        """
        Read the curve at an arbitrary tenor.

        With ``in_variance`` (the default) the interpolation is linear in *total
        variance* ``σ²·T`` — the same convention Cboe uses to roll two listed
        expirations into the constant-maturity VIX, and the only one that keeps
        the implied variance additive across time. Set it False for naive
        linear-in-vol interpolation.

        Tenors outside the grid are clamped to the nearest endpoint rather than
        extrapolated: extrapolating a variance curve past its last quoted tenor
        produces confidently wrong numbers.
        """
        if days <= 0.0:
            raise ValueError(f"days must be positive, got {days}")
        t = self.tenors
        v = self.levels
        if days <= t[0]:
            return float(v[0])
        if days >= t[-1]:
            return float(v[-1])
        j = int(np.searchsorted(t, days, side="left"))
        t0, t1 = float(t[j - 1]), float(t[j])
        v0, v1 = float(v[j - 1]), float(v[j])
        if not in_variance:
            w = (t1 - days) / (t1 - t0)
            return w * v0 + (1.0 - w) * v1
        w = (t1 - days) / (t1 - t0)
        total = w * v0 * v0 * t0 + (1.0 - w) * v1 * v1 * t1
        return math.sqrt(total / days)

    def slope(self, near_days: float = 30.0, far_days: float = 93.0) -> float:
        """Ratio of the far tenor to the near tenor (``> 1`` is contango)."""
        near = self.interpolate(near_days)
        if near == 0.0:
            return math.nan
        return self.interpolate(far_days) / near

    def as_frame(self) -> pl.DataFrame:
        """Pack the curve into a two-column polars frame."""
        return pl.DataFrame({"tenor_days": self.tenors, "level": self.levels})


@dataclass(slots=True, frozen=True)
class TermStructureResult:
    """
    Term-structure diagnostics over time for one near/far tenor pair.

    Attributes
    ----------
    ratio       ``far / near`` (``> 1`` is contango).
    spread      ``far - near`` in index points.
    slope       Spread per 30 calendar days of tenor gap.
    roll_yield  Annualised carry of a *long* volatility position rolling along
                the curve; negative in contango.
    state       Per-observation :class:`CurveState`.
    near_days   Tenor of the near leg, in calendar days.
    far_days    Tenor of the far leg, in calendar days.
    """

    ratio: np.ndarray
    spread: np.ndarray
    slope: np.ndarray
    roll_yield: np.ndarray
    state: list[CurveState]
    near_days: float
    far_days: float

    def as_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "ratio": self.ratio,
                "spread": self.spread,
                "slope": self.slope,
                "roll_yield": self.roll_yield,
                "state": [str(s) for s in self.state],
            }
        )


@dataclass(slots=True, frozen=True)
class CurvePCAResult:
    """
    Principal components of a volatility term-structure panel.

    The first three components of a vol curve carry the standard
    level / slope / curvature interpretation; ``explained_variance_ratio``
    says how much of that reading is actually supported by the data.

    Attributes
    ----------
    components                Loadings, ``(n_components, n_tenors)``.
    scores                    Per-observation factor scores, ``(n_obs, n_components)``.
    explained_variance        Eigenvalues of the covariance matrix.
    explained_variance_ratio  Eigenvalues normalised to sum to 1.
    mean                      Per-tenor mean removed before decomposition.
    tenors                    The tenor grid, for labelling loadings.
    """

    components: np.ndarray
    scores: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    mean: np.ndarray
    tenors: np.ndarray

    def factor(self, i: int) -> np.ndarray:
        """Score series of the ``i``-th component (0 = level, 1 = slope, …)."""
        return self.scores[:, i]


@dataclass(slots=True, frozen=True)
class VRPResult:
    """
    Variance risk premium: what implied volatility charged versus what was
    delivered.

    Attributes
    ----------
    implied   Implied volatility input, aligned to the output index.
    realized  Realized volatility compared against it.
    premium   ``implied − realized`` in variance or vol units (see ``in_variance``).
    ratio     ``implied / realized``.
    forward_looking  True when ``realized`` was measured *after* each implied
                     observation (ex-post VRP). Such a series must never be fed
                     to a backtest as a feature — see :mod:`qufin.volatility.vrp`.
    in_variance      True when ``premium`` is a variance difference.
    """

    implied: np.ndarray
    realized: np.ndarray
    premium: np.ndarray
    ratio: np.ndarray
    forward_looking: bool
    in_variance: bool

    def as_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "implied": self.implied,
                "realized": self.realized,
                "premium": self.premium,
                "ratio": self.ratio,
            }
        )


@dataclass(slots=True, frozen=True)
class VolRegimeResult:
    """
    Volatility-level regime from a trailing percentile rank.

    Attributes
    ----------
    percentile   Rank of each observation within its trailing window, in [0, 1].
    state        Per-observation :class:`VolRegime`.
    compression  Short-horizon dispersion divided by long-horizon dispersion;
                 values well below 1 mark a compressed, coiled market.
    window       Lookback used for the percentile rank.
    """

    percentile: np.ndarray
    state: list[VolRegime]
    compression: np.ndarray
    window: int

    def as_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "percentile": self.percentile,
                "state": [str(s) for s in self.state],
                "compression": self.compression,
            }
        )


@dataclass(slots=True, frozen=True)
class VolConeResult:
    """
    Volatility cone — the historical distribution of realized volatility at
    several horizons, with the latest reading placed inside it.

    Attributes
    ----------
    horizons     Estimation windows in bars, ascending.
    quantiles    Quantile levels the cone was evaluated at, in [0, 1].
    grid         ``(n_horizons, n_quantiles)`` matrix of realized-vol quantiles.
    current      Latest realized vol at each horizon.
    current_rank Percentile of ``current`` within each horizon's history.
    """

    horizons: np.ndarray
    quantiles: np.ndarray
    grid: np.ndarray
    current: np.ndarray
    current_rank: np.ndarray

    def as_frame(self) -> pl.DataFrame:
        cols: dict[str, Any] = {"horizon": self.horizons}
        for j, q in enumerate(self.quantiles):
            cols[f"q{int(round(float(q) * 100)):02d}"] = self.grid[:, j]
        cols["current"] = self.current
        cols["current_rank"] = self.current_rank
        return pl.DataFrame(cols)
