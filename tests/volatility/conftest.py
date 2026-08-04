"""Shared fixtures for volatility-structure tests."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest


@pytest.fixture
def vix_series() -> np.ndarray:
    """Deterministic 800-bar mean-reverting VIX-like series in index points."""
    rng = np.random.default_rng(7)
    n = 800
    x = np.empty(n, dtype=np.float64)
    x[0] = 18.0
    for i in range(1, n):
        x[i] = max(8.0, x[i - 1] + 0.08 * (17.0 - x[i - 1]) + rng.normal(0.0, 1.1))
    return x


@pytest.fixture
def vix_complex(vix_series: np.ndarray) -> pl.DataFrame:
    """
    A four-tenor vol complex built so the curve is in contango when the level is
    low and inverts when it spikes — the empirical behaviour of the real curve.
    """
    rng = np.random.default_rng(11)
    n = vix_series.shape[0]
    # Spread shrinks and flips negative as the level rises.
    tilt = (17.0 - vix_series) * 0.18
    vix9d = np.maximum(6.0, vix_series - tilt * 0.6 + rng.normal(0.0, 0.3, n))
    vix3m = np.maximum(6.0, vix_series + tilt + rng.normal(0.0, 0.3, n))
    vix6m = np.maximum(6.0, vix_series + tilt * 1.4 + rng.normal(0.0, 0.3, n))
    ts = pl.datetime_range(
        datetime(2020, 1, 1),
        datetime(2020, 1, 1) + timedelta(days=n - 1),
        interval="1d",
        eager=True,
    ).alias("timestamp")
    return pl.DataFrame(
        {
            "timestamp": ts,
            "^VIX9D": vix9d,
            "^VIX": vix_series,
            "^VIX3M": vix3m,
            "^VIX6M": vix6m,
        }
    )


@pytest.fixture
def spx_close() -> np.ndarray:
    """Deterministic 800-bar equity close series."""
    rng = np.random.default_rng(13)
    rets = rng.normal(0.0003, 0.011, size=800)
    return 3000.0 * np.exp(np.cumsum(rets))
