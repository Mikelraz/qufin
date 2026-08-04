"""Tests for volatility regime classification."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.volatility import (
    VolRegime,
    classify_regime,
    compression_score,
    rolling_percentile,
    rolling_zscore,
    vol_regime,
)


def test_rolling_percentile_bounds_and_warmup(vix_series: np.ndarray) -> None:
    p = rolling_percentile(vix_series, window=252)
    assert np.isnan(p[:251]).all()
    valid = p[251:]
    assert np.isfinite(valid).all()
    assert ((valid >= 0.0) & (valid <= 1.0)).all()


def test_rolling_percentile_ranks_monotone_series_at_top() -> None:
    p = rolling_percentile(np.arange(100, dtype=np.float64), window=20)
    assert p[19:] == pytest.approx(1.0)


def test_rolling_percentile_ranks_falling_series_at_bottom() -> None:
    p = rolling_percentile(np.arange(100, 0, -1, dtype=np.float64), window=20)
    assert p[19:] == pytest.approx(0.0)


def test_rolling_percentile_skips_nans() -> None:
    x = np.arange(60, dtype=np.float64)
    x[10] = np.nan
    p = rolling_percentile(x, window=20, min_valid=5)
    assert np.isnan(p[10])
    assert np.isfinite(p[19:]).all()


def test_rolling_percentile_respects_min_valid() -> None:
    x = np.full(40, np.nan)
    x[::10] = 1.0
    p = rolling_percentile(x, window=20, min_valid=10)
    assert np.isnan(p).all()


def test_rolling_zscore_centres_on_window_mean() -> None:
    x = np.concatenate([np.full(50, 10.0), np.array([20.0])])
    z = rolling_zscore(x, window=50)
    assert z[-1] > 0.0
    assert np.isnan(z[:49]).all()


def test_compression_score_low_when_recent_range_narrows() -> None:
    rng = np.random.default_rng(3)
    noisy = rng.normal(20.0, 4.0, size=300)
    calm = np.concatenate([noisy, rng.normal(20.0, 0.2, size=60)])
    score = compression_score(calm, fast=21, slow=252)
    assert score[-1] < 0.5


def test_compression_score_high_during_expansion() -> None:
    # Mean held constant across both halves: a level shift would inflate the
    # slow leg's dispersion too, muddying what the ratio is being asked about.
    rng = np.random.default_rng(4)
    calm = rng.normal(15.0, 0.3, size=300)
    burst = np.concatenate([calm, rng.normal(15.0, 8.0, size=40)])
    score = compression_score(burst, fast=21, slow=252)
    assert score[-1] > 1.0
    # The last fully-calm bar sits near parity: both legs see the same regime.
    assert score[299] == pytest.approx(1.0, abs=0.35)
    assert score[-1] > score[299]


def test_compression_score_rejects_bad_windows(vix_series: np.ndarray) -> None:
    with pytest.raises(ValueError, match="must exceed"):
        compression_score(vix_series, fast=252, slow=21)


def test_classify_regime_bands() -> None:
    pct = np.array([0.05, 0.5, 0.85, 0.99, np.nan])
    states = classify_regime(pct)
    assert states == [
        VolRegime.COMPRESSED,
        VolRegime.NORMAL,
        VolRegime.ELEVATED,
        VolRegime.STRESSED,
        VolRegime.NORMAL,
    ]


def test_classify_regime_rejects_unordered_thresholds() -> None:
    with pytest.raises(ValueError, match="ascending"):
        classify_regime(np.array([0.5]), thresholds=(0.8, 0.2, 0.95))


def test_vol_regime_shapes_and_frame(vix_series: np.ndarray) -> None:
    res = vol_regime(vix_series, window=252)
    n = vix_series.shape[0]
    assert res.percentile.shape[0] == n
    assert res.compression.shape[0] == n
    assert len(res.state) == n
    assert res.window == 252
    assert res.as_frame().height == n


def test_vol_regime_stress_labels_track_the_highs(vix_series: np.ndarray) -> None:
    res = vol_regime(vix_series, window=252)
    stressed = np.array([s is VolRegime.STRESSED for s in res.state])
    compressed = np.array([s is VolRegime.COMPRESSED for s in res.state])
    assert stressed.any() and compressed.any()
    assert vix_series[stressed].mean() > vix_series[compressed].mean()
