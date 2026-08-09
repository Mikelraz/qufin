"""
The look-ahead invariants, in one place.

Every check here has the same shape: run the pipeline on a prefix of the data,
run it again on the full sample, and assert the prefix's last values match the
full sample's values at that index.  Anything that peeks at the future — a
smoothed state, a full-sample volatility, a model fit on data it is then applied
to, a mis-shifted position — breaks at least one of them.

These are the tests that must never be relaxed to make a backtest look better.
"""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import (
    US_PAIR,
    BreadthConfig,
    KalmanConfig,
    PairPrices,
    RegimeConfig,
    SignalConfig,
    SizingConfig,
    ValidationConfig,
    assert_filtered_is_causal,
    filtered_regime_path,
    local_linear_trend,
    run_backtest,
    size_positions,
    synthetic_pair,
)

_KALMAN = KalmanConfig(sigma_halflife=20, sigma_min_periods=40)
_REGIME = RegimeConfig(min_train=300, refit_every=60, n_init=2, max_iter=60)
_SIZING = SizingConfig(vol_halflife=20, vol_min_periods=20, kelly_warmup=60)
_CONFIG = BreadthConfig(
    universe=US_PAIR,
    kalman=_KALMAN,
    regime=_REGIME,
    signal=SignalConfig(),
    sizing=_SIZING,
    validation=ValidationConfig(train_size=300, test_size=100, step=100, embargo=100, purge=10),
)


def _prices(n: int = 1200, seed: int = 5) -> PairPrices:
    prices, _ = synthetic_pair(US_PAIR, n_days=n, seed=seed)
    return prices


def _truncate(prices: PairPrices, cut: int) -> PairPrices:
    return PairPrices(
        prices.dates[:cut],
        prices.breadth[:cut],
        prices.benchmark[:cut],
        prices.universe,
        prices.as_of,
    )


# ---------------------------------------------------------------------------
# Kalman
# ---------------------------------------------------------------------------


def test_kalman_filtered_state_is_causal() -> None:
    x = _prices().log_ratio()
    assert_filtered_is_causal(x, _KALMAN, checkpoints=10)


def test_kalman_level_at_t_ignores_a_later_shock() -> None:
    x = _prices(n=600).log_ratio()
    shocked = x.copy()
    shocked[400:] += 0.25  # a large, permanent later dislocation

    base = local_linear_trend(x, _KALMAN)
    after = local_linear_trend(shocked, _KALMAN)
    np.testing.assert_allclose(base.level[:400], after.level[:400], rtol=1e-12)
    np.testing.assert_allclose(base.z[:400], after.z[:400], rtol=1e-12, atol=1e-12)
    assert base.level[450] != pytest.approx(after.level[450])


# ---------------------------------------------------------------------------
# HMM
# ---------------------------------------------------------------------------


def test_regime_probability_at_t_ignores_later_observations() -> None:
    x = _prices(n=1000, seed=6).log_ratio()
    full = filtered_regime_path(x, _REGIME)
    for cut in (500, 700, 900):
        prefix = filtered_regime_path(x[:cut], _REGIME)
        np.testing.assert_allclose(prefix.p_broad, full.p_broad[:cut], rtol=1e-10, atol=1e-12)


def test_every_regime_model_predates_the_bars_it_scores() -> None:
    x = _prices(n=1000, seed=7).log_ratio()
    path = filtered_regime_path(x, _REGIME)
    for f in path.fits:
        # The training window is ΔX[:train_end]; the first bar it governs is the
        # first ΔX observation it has not seen.
        assert f.applies_from >= f.train_end


def test_regime_scale_comes_from_the_first_training_window_only() -> None:
    """
    Standardisation must not be a back door for the full sample's variance.
    """
    x = _prices(n=1000, seed=8).log_ratio()
    louder = x.copy()
    louder[600:] = louder[599] + np.cumsum(np.diff(x[599:]) * 6.0)

    base = filtered_regime_path(x, _REGIME)
    after = filtered_regime_path(louder, _REGIME)
    np.testing.assert_allclose(base.p_broad[:600], after.p_broad[:600], rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------


def test_vol_estimate_and_kelly_target_are_causal() -> None:
    rng = np.random.default_rng(9)
    r = rng.normal(0.0002, 0.003, size=800)
    s = np.tanh(rng.normal(0.0, 1.0, size=800))

    full = size_positions(s, r, _SIZING)
    for cut in (400, 600, 799):
        prefix = size_positions(s[:cut], r[:cut], _SIZING)
        assert prefix.sigma[-1] == pytest.approx(full.sigma[cut - 1], rel=1e-12)
        assert prefix.vol_target[-1] == pytest.approx(full.vol_target[cut - 1], rel=1e-12)
        assert prefix.target[-1] == pytest.approx(full.target[cut - 1], rel=1e-12, abs=1e-15)


def test_exposure_cannot_earn_its_own_bar() -> None:
    prices = _prices(n=900, seed=10)
    paths = run_backtest(prices, _CONFIG)

    # Perturbing the last bar's return must not change any earlier position.
    bumped = prices.breadth.copy()
    bumped[-1] *= 1.10
    other = run_backtest(
        PairPrices(prices.dates, bumped, prices.benchmark, prices.universe, prices.as_of),
        _CONFIG,
    )
    np.testing.assert_allclose(
        paths.positions.exposure, other.positions.exposure, rtol=1e-9, atol=1e-14
    )


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cut", [600, 800, 1000])
def test_whole_pipeline_is_causal(cut: int) -> None:
    prices = _prices(n=1200, seed=11)
    full = run_backtest(prices, _CONFIG)
    prefix = run_backtest(_truncate(prices, cut), _CONFIG)

    for name, a, b in (
        ("z", prefix.trend.z, full.trend.z[:cut]),
        ("p_broad", prefix.regime.p_broad, full.regime.p_broad[:cut]),
        ("signal", prefix.signal.signal, full.signal.signal[:cut]),
        ("exposure", prefix.positions.exposure, full.positions.exposure[:cut]),
        ("net_return", prefix.net_return, full.net_return[:cut]),
    ):
        np.testing.assert_allclose(
            a, b, rtol=1e-9, atol=1e-12, err_msg=f"{name} changed when future data was added"
        )
