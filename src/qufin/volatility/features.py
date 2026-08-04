"""
Lag-safe assembly of volatility-structure features for downstream models.

Everything in this subpackage is computed contemporaneously: a term-structure
ratio at bar ``t`` describes the curve as of the close of ``t``. Joining such a
column onto bar ``t``'s return produces a backtest that cannot be traded,
because implied volatility indices are computed from option prices that move
with spot — the correlation between same-bar S&P returns and same-bar VIX
changes is roughly −0.7 to −0.8 and is *mechanical*, not predictive. A model fed
same-bar VIX changes will "discover" it and report an excellent Sharpe ratio
that evaporates live.

:func:`vol_structure_features` therefore shifts every derived column by ``lag``
bars (default 1) before returning them, so row ``t`` carries only information
observable at the close of ``t − lag``. This mirrors the invariant the backtest
engine enforces on bars (``tests/trading/engine/test_lookahead.py``) and extends
it to the exogenous vol panel, which the engine cannot police on its own.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from ._types import VRPResult, to_numpy_1d
from .regime import compression_score, rolling_percentile, rolling_zscore
from .term_structure import term_structure
from .vrp import ex_ante_vrp

_FEATURE_PREFIX = "vol_"


def vol_structure_features(
    timestamps: Sequence[object] | pl.Series,
    near: object,
    far: object,
    *,
    underlying_close: object | None = None,
    near_days: float = 30.0,
    far_days: float = 93.0,
    window: int = 252,
    fast: int = 21,
    rv_window: int = 21,
    flat_band: float = 0.0,
    lag: int = 1,
) -> pl.DataFrame:
    """
    Build a lagged volatility-structure feature frame.

    Parameters
    ----------
    timestamps
        Index for the output frame; never shifted.
    near, far
        Aligned constant-maturity implied volatility indices (``^VIX`` and
        ``^VIX3M`` by default).
    underlying_close
        Optional underlying closes. When supplied, an ex-ante variance risk
        premium column is added.
    lag
        Bars to shift every derived column. The default of 1 makes row ``t``
        safe to use against bar ``t``'s return. ``lag=0`` returns
        contemporaneous values for charting and research — never pass it to a
        backtest.

    Returns
    -------
    polars.DataFrame
        ``timestamp`` plus ``vol_``-prefixed feature columns, all shifted by
        ``lag``.
    """
    if lag < 0:
        raise ValueError(f"lag must be non-negative, got {lag}")
    n_arr = to_numpy_1d(near)
    f_arr = to_numpy_1d(far)
    ts = timestamps if isinstance(timestamps, pl.Series) else pl.Series("timestamp", timestamps)
    if ts.len() != n_arr.shape[0]:
        raise ValueError(f"timestamps length {ts.len()} != series length {n_arr.shape[0]}")

    ts_struct = term_structure(
        n_arr,
        f_arr,
        near_days=near_days,
        far_days=far_days,
        flat_band=flat_band,
    )
    cols: dict[str, object] = {
        f"{_FEATURE_PREFIX}near": n_arr,
        f"{_FEATURE_PREFIX}far": f_arr,
        f"{_FEATURE_PREFIX}ratio": ts_struct.ratio,
        f"{_FEATURE_PREFIX}spread": ts_struct.spread,
        f"{_FEATURE_PREFIX}slope": ts_struct.slope,
        f"{_FEATURE_PREFIX}roll_yield": ts_struct.roll_yield,
        f"{_FEATURE_PREFIX}state": [str(s) for s in ts_struct.state],
        f"{_FEATURE_PREFIX}percentile": rolling_percentile(n_arr, window=window),
        f"{_FEATURE_PREFIX}zscore": rolling_zscore(n_arr, window=window),
        f"{_FEATURE_PREFIX}compression": compression_score(n_arr, fast=fast, slow=window),
        f"{_FEATURE_PREFIX}ratio_percentile": rolling_percentile(ts_struct.ratio, window=window),
    }

    if underlying_close is not None:
        close = to_numpy_1d(underlying_close)
        if close.shape[0] != n_arr.shape[0]:
            raise ValueError(
                f"underlying_close length {close.shape[0]} != series length {n_arr.shape[0]}"
            )
        vrp = ex_ante_vrp(n_arr, close, window=rv_window)
        cols[f"{_FEATURE_PREFIX}vrp"] = vrp.premium
        cols[f"{_FEATURE_PREFIX}vrp_ratio"] = vrp.ratio

    frame = pl.DataFrame({"timestamp": ts, **cols})
    if lag == 0:
        return frame
    feature_cols = [c for c in frame.columns if c != "timestamp"]
    return frame.with_columns(pl.col(c).shift(lag) for c in feature_cols)


def embed_vrp(frame: pl.DataFrame, vrp: VRPResult, *, name: str = "vol_vrp") -> pl.DataFrame:
    """
    Attach a :class:`~qufin.volatility._types.VRPResult` to a feature frame.

    Refuses forward-looking results — an ex-post VRP encodes the realized
    volatility that had not happened yet at the row it sits on, and is a
    label, not a feature. Use it as a training target via a separate column
    built deliberately, not through this helper.
    """
    if vrp.forward_looking:
        raise ValueError(
            "refusing to embed a forward-looking VRP as a feature; "
            "ex_post_vrp is research/labelling only — use ex_ante_vrp"
        )
    if vrp.premium.shape[0] != frame.height:
        raise ValueError(f"VRP length {vrp.premium.shape[0]} != frame height {frame.height}")
    return frame.with_columns(pl.Series(name, vrp.premium))


def join_on_bars(
    bars: pl.DataFrame,
    features: pl.DataFrame,
    *,
    on: str = "timestamp",
) -> pl.DataFrame:
    """
    As-of join a feature frame onto a bar frame.

    Uses a backward :func:`polars.DataFrame.join_asof`, so a bar whose exact
    timestamp is missing from the vol panel — a half day, an index holiday
    mismatch — picks up the most recent *earlier* vol observation and never a
    later one. A plain equality join would silently drop those bars; a forward
    join would leak.
    """
    for name, df in (("bars", bars), ("features", features)):
        if on not in df.columns:
            raise ValueError(f"{name} frame is missing the join column {on!r}")
    return bars.sort(on).join_asof(features.sort(on), on=on, strategy="backward")


def summarize(features: pl.DataFrame) -> pl.DataFrame:
    """Per-column count / mean / std / min / median / max of the numeric features."""
    numeric = [
        c
        for c, dt in zip(features.columns, features.dtypes, strict=True)
        if dt.is_numeric() and c != "timestamp"
    ]
    rows: list[dict[str, object]] = []
    for c in numeric:
        v = features[c].to_numpy().astype(np.float64)
        good = v[np.isfinite(v)]
        rows.append(
            {
                "feature": c,
                "count": int(good.shape[0]),
                "mean": float(np.mean(good)) if good.size else float("nan"),
                "std": float(np.std(good, ddof=1)) if good.size > 1 else float("nan"),
                "min": float(np.min(good)) if good.size else float("nan"),
                "median": float(np.median(good)) if good.size else float("nan"),
                "max": float(np.max(good)) if good.size else float("nan"),
            }
        )
    return pl.DataFrame(rows)


__all__ = ["embed_vrp", "join_on_bars", "summarize", "vol_structure_features"]
