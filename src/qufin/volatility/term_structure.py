"""
Volatility term structure: curve shape, carry, and constant-maturity readings.

The term structure of implied volatility is the single most informative "high
level" view of a volatility complex. Its *slope* separates calm markets (upward
sloping, or contango — near-dated vol cheap relative to far-dated) from
stressed ones (inverted, or backwardation — the market paying up for immediate
protection), and the slope flips well before the level itself normalises.

Functions here are panel-oriented: pass aligned arrays of two constant-maturity
indices (``^VIX`` and ``^VIX3M``, say) and get per-observation diagnostics back.
:func:`constant_maturity` and :func:`curve_pca` work on a full ``(n_obs,
n_tenors)`` panel when more than two points are available.

Look-ahead warning
------------------
Every quantity here is *contemporaneous*: it describes the curve as of the same
bar. Index returns and same-bar changes in implied volatility are mechanically
correlated (VIX is computed from option prices that move with spot), so a
same-bar term-structure reading joined onto a same-bar return will produce a
backtest that cannot be traded. Feed signals through
:func:`qufin.volatility.features.vol_structure_features`, which lags every
derived column by construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import polars as pl

from ._types import (
    DAYS_PER_YEAR,
    VIX_TENORS,
    CurvePCAResult,
    CurveState,
    TermStructureResult,
    VolCurve,
    check_lengths,
    check_tenors,
    to_numpy_1d,
    to_numpy_2d,
)


def contango_ratio(near: object, far: object) -> np.ndarray:
    """
    Ratio of the far tenor to the near tenor.

    Values above 1 are contango, below 1 backwardation. The ratio is preferred
    over the raw spread for regime work because it is scale-free: a 2-point
    spread means something very different at VIX 12 than at VIX 60.
    """
    n_arr = to_numpy_1d(near)
    f_arr = to_numpy_1d(far)
    check_lengths(n_arr, f_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(n_arr > 0.0, f_arr / n_arr, np.nan)
    return np.asarray(out, dtype=np.float64)


def roll_yield(
    near: object,
    far: object,
    *,
    near_days: float = 30.0,
    far_days: float = 93.0,
) -> np.ndarray:
    """
    Annualised carry earned by a *long* volatility position rolling down the
    curve, assuming the curve shape itself is unchanged.

    ``(near / far − 1) · 365 / (far_days − near_days)``

    In contango this is negative — the structural bleed that decays long-vol
    ETPs such as VXX — and in backwardation positive. Flipping the sign gives
    the carry of the short-vol side.
    """
    if far_days <= near_days:
        raise ValueError(f"far_days ({far_days}) must exceed near_days ({near_days})")
    n_arr = to_numpy_1d(near)
    f_arr = to_numpy_1d(far)
    check_lengths(n_arr, f_arr)
    ann = DAYS_PER_YEAR / (far_days - near_days)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(f_arr > 0.0, (n_arr / f_arr - 1.0) * ann, np.nan)
    return np.asarray(out, dtype=np.float64)


def curve_state(
    near: object,
    far: object,
    *,
    flat_band: float = 0.0,
) -> list[CurveState]:
    """
    Classify each observation as contango, backwardation, or flat.

    ``flat_band`` is a dead zone around parity expressed as a fraction: with
    ``0.02`` the curve must be at least 2% steep in either direction to count,
    which suppresses state chatter when the ratio hovers at 1.
    """
    if flat_band < 0.0:
        raise ValueError(f"flat_band must be non-negative, got {flat_band}")
    ratio = contango_ratio(near, far)
    states: list[CurveState] = []
    for r in ratio:
        if not np.isfinite(r):
            states.append(CurveState.FLAT)
        elif r > 1.0 + flat_band:
            states.append(CurveState.CONTANGO)
        elif r < 1.0 - flat_band:
            states.append(CurveState.BACKWARDATION)
        else:
            states.append(CurveState.FLAT)
    return states


def term_structure(
    near: object,
    far: object,
    *,
    near_days: float = 30.0,
    far_days: float = 93.0,
    flat_band: float = 0.0,
) -> TermStructureResult:
    """
    Full term-structure diagnostic for a near/far constant-maturity pair.

    The defaults describe the ``^VIX`` / ``^VIX3M`` pair — 30 and 93 calendar
    days — which is the canonical equity-vol slope.
    """
    n_arr = to_numpy_1d(near)
    f_arr = to_numpy_1d(far)
    check_lengths(n_arr, f_arr)
    if far_days <= near_days:
        raise ValueError(f"far_days ({far_days}) must exceed near_days ({near_days})")

    spread = f_arr - n_arr
    slope = spread * (30.0 / (far_days - near_days))
    return TermStructureResult(
        ratio=contango_ratio(n_arr, f_arr),
        spread=spread,
        slope=slope,
        roll_yield=roll_yield(n_arr, f_arr, near_days=near_days, far_days=far_days),
        state=curve_state(n_arr, f_arr, flat_band=flat_band),
        near_days=near_days,
        far_days=far_days,
    )


def constant_maturity(
    levels: object,
    tenors: object,
    target_days: float,
    *,
    in_variance: bool = True,
) -> np.ndarray:
    """
    Interpolate a panel of curve observations to one constant maturity.

    ``levels`` is ``(n_obs, n_tenors)`` with ``tenors`` ascending in calendar
    days. Interpolation is linear in total variance ``σ²·T`` by default, the
    convention Cboe uses when blending two listed expirations into VIX itself;
    ``in_variance=False`` falls back to linear-in-vol.

    Targets outside the quoted grid are clamped to the nearest endpoint. A
    variance curve extrapolated past its last quoted tenor is not information,
    and silently returning one would be worse than refusing to.
    """
    mat = to_numpy_2d(levels)
    t = to_numpy_1d(tenors)
    check_tenors(t)
    if mat.shape[1] != t.shape[0]:
        raise ValueError(f"levels has {mat.shape[1]} columns but {t.shape[0]} tenors were given")
    if target_days <= 0.0:
        raise ValueError(f"target_days must be positive, got {target_days}")

    if target_days <= t[0]:
        return np.ascontiguousarray(mat[:, 0])
    if target_days >= t[-1]:
        return np.ascontiguousarray(mat[:, -1])

    j = int(np.searchsorted(t, target_days, side="left"))
    t0, t1 = float(t[j - 1]), float(t[j])
    v0, v1 = mat[:, j - 1], mat[:, j]
    w = (t1 - target_days) / (t1 - t0)
    if not in_variance:
        return np.ascontiguousarray(w * v0 + (1.0 - w) * v1)
    total = w * v0 * v0 * t0 + (1.0 - w) * v1 * v1 * t1
    with np.errstate(invalid="ignore"):
        out = np.sqrt(np.maximum(total, 0.0) / target_days)
    return np.ascontiguousarray(out)


def curve_pca(
    levels: object,
    tenors: object,
    *,
    n_components: int = 3,
    standardize: bool = False,
) -> CurvePCAResult:
    """
    Decompose a term-structure panel into level / slope / curvature factors.

    Eigendecomposition of the per-tenor covariance matrix. On a volatility curve
    the leading component is almost always a near-parallel *level* shift
    (typically 90%+ of variance), the second a *slope* tilt with loadings that
    change sign across the grid, the third *curvature*. Check
    ``explained_variance_ratio`` before leaning on the third — its loadings are
    frequently noise on short samples.

    Rows containing any non-finite value are dropped before the decomposition;
    ``scores`` is returned with NaN rows in their original positions so it stays
    aligned with the input index.

    ``standardize`` divides each tenor by its standard deviation first. Leave it
    off for vol curves — the natural downward slope of volatility-of-volatility
    across tenors is signal, not a scaling artefact.
    """
    mat = to_numpy_2d(levels)
    t = to_numpy_1d(tenors)
    check_tenors(t)
    if mat.shape[1] != t.shape[0]:
        raise ValueError(f"levels has {mat.shape[1]} columns but {t.shape[0]} tenors were given")
    n_tenors = mat.shape[1]
    if n_components < 1 or n_components > n_tenors:
        raise ValueError(f"n_components must be in [1, {n_tenors}], got {n_components}")

    good = np.all(np.isfinite(mat), axis=1)
    clean = mat[good]
    if clean.shape[0] <= n_tenors:
        raise ValueError(
            f"need more complete observations than tenors: "
            f"got {clean.shape[0]} rows, {n_tenors} tenors"
        )

    mean = clean.mean(axis=0)
    centered = clean - mean
    scale = np.ones(n_tenors, dtype=np.float64)
    if standardize:
        sd = centered.std(axis=0, ddof=1)
        scale = np.where(sd > 0.0, sd, 1.0)
        centered = centered / scale

    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(np.atleast_2d(cov))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # eigh's sign convention is arbitrary; anchor each loading vector so its
    # largest-magnitude element is positive, making factor scores comparable
    # across refits and samples.
    for k in range(eigvecs.shape[1]):
        if eigvecs[int(np.argmax(np.abs(eigvecs[:, k]))), k] < 0.0:
            eigvecs[:, k] = -eigvecs[:, k]

    comps = np.ascontiguousarray(eigvecs[:, :n_components].T)
    total_var = float(np.sum(eigvals))
    ratio = eigvals[:n_components] / total_var if total_var > 0.0 else np.full(n_components, np.nan)

    scores = np.full((mat.shape[0], n_components), np.nan, dtype=np.float64)
    scores[good] = centered @ comps.T

    return CurvePCAResult(
        components=comps,
        scores=scores,
        explained_variance=np.ascontiguousarray(eigvals[:n_components]),
        explained_variance_ratio=np.ascontiguousarray(ratio),
        mean=mean * scale if standardize else mean,
        tenors=t,
    )


def curve_panel(
    frame: pl.DataFrame,
    symbols: Sequence[str] | None = None,
    *,
    tenors: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract an ascending ``(tenors, levels)`` panel from a frame of named
    volatility-index columns.

    ``symbols`` defaults to whichever keys of
    :data:`~qufin.volatility._types.VIX_TENORS` are present in ``frame``.
    Supply ``tenors`` explicitly for columns the table does not know about.
    Columns are reordered into ascending tenor order regardless of frame order.
    """
    names: list[str] = (
        [s for s in VIX_TENORS if s in frame.columns] if symbols is None else list(symbols)
    )
    if not names:
        raise ValueError(
            f"no known volatility-index columns in frame; got {frame.columns}. "
            "Pass symbols= explicitly."
        )
    missing = [s for s in names if s not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing columns: {missing}")

    if tenors is None:
        unknown = [s for s in names if s not in VIX_TENORS]
        if unknown:
            raise ValueError(f"no default tenor for {unknown}; pass tenors= explicitly")
        t = np.asarray([VIX_TENORS[s] for s in names], dtype=np.float64)
    else:
        if len(tenors) != len(names):
            raise ValueError(f"got {len(tenors)} tenors for {len(names)} symbols")
        t = np.asarray(tenors, dtype=np.float64)

    order = np.argsort(t)
    t = t[order]
    check_tenors(t)
    ordered = [names[int(i)] for i in order]
    levels = frame.select(ordered).to_numpy().astype(np.float64)
    return t, np.ascontiguousarray(levels)


def curve_from_frame(
    frame: pl.DataFrame,
    *,
    row: int = -1,
    symbols: Sequence[str] | None = None,
    tenors: Sequence[float] | None = None,
    timestamp_col: str = "timestamp",
    symbol: str = "",
) -> VolCurve:
    """
    Build a single-date :class:`~qufin.volatility._types.VolCurve` from one row
    of a vol-complex frame. ``row=-1`` (the default) takes the latest.
    """
    if frame.height == 0:
        raise ValueError("frame is empty")
    t, levels = curve_panel(frame, symbols, tenors=tenors)
    idx = row if row >= 0 else frame.height + row
    if not 0 <= idx < frame.height:
        raise IndexError(f"row {row} out of range for frame of height {frame.height}")

    as_of: datetime | None = None
    if timestamp_col in frame.columns:
        value = frame[timestamp_col][idx]
        if isinstance(value, datetime):
            as_of = value
    return VolCurve(tenors=t, levels=np.ascontiguousarray(levels[idx]), as_of=as_of, symbol=symbol)


__all__ = [
    "constant_maturity",
    "contango_ratio",
    "curve_from_frame",
    "curve_panel",
    "curve_pca",
    "curve_state",
    "roll_yield",
    "term_structure",
]
