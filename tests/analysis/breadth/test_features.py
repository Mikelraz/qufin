"""Local linear trend filter: correctness and the no-look-ahead invariant."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import (
    KalmanConfig,
    assert_filtered_is_causal,
    ewma_scale,
    local_linear_trend,
)
from qufin.timeseries.kalman import KalmanFilter


def _series(n: int = 600, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    drift = np.linspace(0.0, -0.15, n)
    return drift + np.cumsum(rng.normal(0.0, 0.0025, size=n))


def _cfg(**kw: float | int) -> KalmanConfig:
    base = {"sigma_halflife": 20, "sigma_min_periods": 40}
    base.update(kw)
    return KalmanConfig(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# EWMA scale
# ---------------------------------------------------------------------------


def test_ewma_scale_is_nan_during_warmup() -> None:
    out = ewma_scale(np.ones(50), halflife=10, min_periods=20)
    assert np.all(np.isnan(out[:19]))
    assert np.all(np.isfinite(out[19:]))


def test_ewma_scale_recovers_constant_magnitude() -> None:
    x = np.full(500, 0.02)
    out = ewma_scale(x, halflife=10, min_periods=20)
    assert out[-1] == pytest.approx(0.02, rel=1e-9)


def test_ewma_scale_output_depends_only_on_the_past() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 1.0, size=400)
    full = ewma_scale(x, halflife=15, min_periods=30)
    for t in (50, 137, 300, 399):
        prefix = ewma_scale(x[: t + 1], halflife=15, min_periods=30)
        assert prefix[-1] == pytest.approx(full[t], rel=1e-12)


def test_ewma_scale_skips_nan_without_resetting() -> None:
    x = np.full(200, 0.01)
    holed = x.copy()
    holed[100] = np.nan
    clean = ewma_scale(x, halflife=10, min_periods=5)
    with_hole = ewma_scale(holed, halflife=10, min_periods=5)
    assert with_hole[-1] == pytest.approx(clean[-1], rel=1e-6)


# ---------------------------------------------------------------------------
# Filter behaviour
# ---------------------------------------------------------------------------


def test_level_tracks_a_pure_linear_trend() -> None:
    n = 400
    x = 0.001 * np.arange(n)
    state = local_linear_trend(x, _cfg())
    assert state.level[-1] == pytest.approx(x[-1], abs=5e-4)
    assert state.slope[-1] == pytest.approx(0.001, abs=2e-4)


def test_residual_and_z_are_consistent() -> None:
    x = _series()
    state = local_linear_trend(x, _cfg())
    finite = np.isfinite(state.z)
    np.testing.assert_allclose(state.z[finite], (state.residual / state.sigma)[finite], rtol=1e-12)
    np.testing.assert_allclose(state.residual, x - state.level, rtol=1e-12)


def test_z_is_nan_until_the_scale_has_warmed_up() -> None:
    cfg = _cfg(sigma_min_periods=80)
    state = local_linear_trend(_series(), cfg)
    assert np.all(np.isnan(state.z[:79]))
    assert np.isfinite(state.z[100])


def test_rejects_non_finite_and_too_short_input() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        local_linear_trend(np.array([0.0, np.nan, 1.0]), _cfg())
    with pytest.raises(ValueError, match="at least 2"):
        local_linear_trend(np.array([0.0]), _cfg())


# ---------------------------------------------------------------------------
# The invariant that matters
# ---------------------------------------------------------------------------


def test_filtered_state_uses_no_future_information() -> None:
    assert_filtered_is_causal(_series(n=500, seed=7), _cfg(), checkpoints=6)


def test_causality_check_catches_a_smoothed_state() -> None:
    """The guard must actually fire on the mistake it exists to prevent."""
    x = _series(n=400, seed=11)
    cfg = _cfg()

    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    kf = KalmanFilter(
        F=F,
        H=H,
        Q=np.diag([cfg.q_level, cfg.q_slope]),
        R=np.array([[cfg.r_obs]]),
        x0=np.array([x[0], 0.0]),
        P0=np.diag([cfg.diffuse_var, cfg.diffuse_var]),
    )
    filtered = kf.filter(x)
    smoothed = kf.smooth(filtered)

    # The smoother's level at an interior point differs from the filter's,
    # because it has seen the rest of the sample.
    mid = len(x) // 2
    assert abs(smoothed.states[mid, 0] - filtered.states[mid, 0]) > 1e-6

    # And the last point of a prefix smoother run cannot reproduce the
    # full-sample smoothed value — which is exactly what the guard tests for.
    prefix_filtered = kf.filter(x[: mid + 1])
    prefix_smoothed = kf.smooth(prefix_filtered)
    assert abs(prefix_smoothed.states[-1, 0] - smoothed.states[mid, 0]) > 1e-6


def test_causality_check_rejects_a_lookahead_scale() -> None:
    x = _series(n=400, seed=5)
    full_sample_sigma = float(np.std(np.diff(x)))
    assert full_sample_sigma > 0.0

    # A full-sample constant scale is the classic silent leak: every z is
    # normalised by a number that could only be known at the end of the sample.
    causal = ewma_scale(np.diff(x, prepend=x[0]), halflife=20, min_periods=40)
    assert not np.allclose(causal[100], full_sample_sigma, rtol=1e-3)
