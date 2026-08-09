"""Position sizing: vol targeting, out-of-sample Kelly, no-trade band, lag."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import SizingConfig, size_positions, spread_returns
from qufin.analysis.breadth._types import TRADING_DAYS
from qufin.analysis.breadth.sizing import expanding_oos_sharpe


def _cfg(**kw: float | int) -> SizingConfig:
    base: dict[str, float | int] = {
        "max_vol_target": 0.10,
        "kelly_fraction": 0.25,
        "prior_sharpe": 0.40,
        "kelly_warmup": 50,
        "vol_halflife": 20,
        "vol_min_periods": 20,
        "rebalance_band": 0.0,
    }
    base.update(kw)
    return SizingConfig(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Spread returns
# ---------------------------------------------------------------------------


def test_spread_return_is_the_difference_of_leg_returns() -> None:
    breadth = np.array([100.0, 101.0, 102.0])
    benchmark = np.array([100.0, 100.5, 102.0])
    out = spread_returns(breadth, benchmark)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(0.01 - 0.005)
    assert out[2] == pytest.approx(1.0 / 101.0 - 1.5 / 100.5)


def test_identical_legs_produce_no_spread_return() -> None:
    p = np.cumprod(1.0 + np.random.default_rng(0).normal(0.0, 0.01, 200)) * 100.0
    np.testing.assert_allclose(spread_returns(p, p), 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Out-of-sample Sharpe
# ---------------------------------------------------------------------------


def test_expanding_sharpe_never_sees_the_current_bar() -> None:
    r = np.zeros(100)
    r[60] = 10.0  # one enormous return
    out = expanding_oos_sharpe(r, warmup=10, prior=0.0)
    # The bar it happens on must not know about it; the next one must.
    assert out[60] == pytest.approx(0.0)
    assert out[61] != 0.0


def test_expanding_sharpe_falls_back_to_the_prior_during_warmup() -> None:
    rng = np.random.default_rng(2)
    out = expanding_oos_sharpe(rng.normal(0.0, 0.01, 200), warmup=50, prior=0.4)
    assert np.all(out[:50] == pytest.approx(0.4))


def test_expanding_sharpe_recovers_a_known_value() -> None:
    r = np.full(300, 0.001)
    r[1::2] = 0.0003
    out = expanding_oos_sharpe(r, warmup=10, prior=0.0)
    past = r[:250]
    want = float(np.mean(past) / np.std(past)) * np.sqrt(TRADING_DAYS)
    assert out[250] == pytest.approx(want, rel=1e-9)


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------


def _random_case(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0002, 0.003, size=n)
    s = np.tanh(rng.normal(0.0, 1.0, size=n))
    return s, r


def test_realised_vol_lands_near_the_target() -> None:
    """A constant full-strength signal must produce a book at the vol target."""
    rng = np.random.default_rng(5)
    r = rng.normal(0.0, 0.004, size=3000)
    cfg = _cfg(kelly_fraction=1.0, prior_sharpe=0.10, kelly_warmup=10**9)
    sized = size_positions(np.ones(3000), r, cfg)
    live = np.abs(sized.exposure) > 0
    realised = float(np.std(sized.exposure[live] * r[live])) * np.sqrt(TRADING_DAYS)
    assert realised == pytest.approx(0.10, rel=0.15)


def test_leverage_cap_binds() -> None:
    r = np.full(400, 1e-6)  # vanishing vol ⇒ unbounded raw target
    sized = size_positions(np.ones(400), r, _cfg(max_leverage=2.0, vol_floor=0.001))
    assert np.nanmax(np.abs(sized.target)) <= 2.0 + 1e-12
    assert np.nanmax(np.abs(sized.target)) == pytest.approx(2.0)


def test_position_is_lagged_one_bar_behind_the_held_weight() -> None:
    s, r = _random_case()
    sized = size_positions(s, r, _cfg())
    assert sized.exposure[0] == 0.0
    np.testing.assert_allclose(sized.exposure[1:], sized.held[:-1], rtol=1e-12)


def test_exposure_is_zero_while_the_vol_estimate_is_warming_up() -> None:
    s, r = _random_case()
    cfg = _cfg(vol_min_periods=100)
    sized = size_positions(s, r, cfg)
    assert np.all(np.isnan(sized.target[:99]))
    assert np.all(sized.exposure[:100] == 0.0)


def test_signal_sign_carries_through_to_the_position() -> None:
    s, r = _random_case()
    sized = size_positions(s, r, _cfg())
    live = np.isfinite(sized.target) & (sized.target != 0.0) & (s != 0.0)
    np.testing.assert_array_equal(np.sign(sized.target[live]), np.sign(s[live]))


# ---------------------------------------------------------------------------
# No-trade band
# ---------------------------------------------------------------------------


def test_band_suppresses_small_rebalances() -> None:
    s, r = _random_case(seed=9)
    tight = size_positions(s, r, _cfg(rebalance_band=0.0))
    wide = size_positions(s, r, _cfg(rebalance_band=0.25))
    assert float(np.nansum(wide.turnover)) < float(np.nansum(tight.turnover))


def test_band_holds_the_previous_weight_until_the_target_drifts_far_enough() -> None:
    from qufin.analysis.breadth._kernels import rebalance_band_kernel

    target = np.array([0.5, 0.55, 0.59, 0.71, 0.72])
    held = rebalance_band_kernel(target, 0.2)
    # 0.5 taken (from flat, |0.5-0| >= 0.2); small drifts ignored; 0.71 is 0.21 away.
    np.testing.assert_allclose(held, [0.5, 0.5, 0.5, 0.71, 0.71])


def test_band_flattens_the_book_on_a_missing_target() -> None:
    from qufin.analysis.breadth._kernels import rebalance_band_kernel

    held = rebalance_band_kernel(np.array([0.6, np.nan, 0.6]), 0.1)
    np.testing.assert_allclose(held, [0.6, 0.0, 0.6])


def test_turnover_matches_the_exposure_path() -> None:
    s, r = _random_case(seed=12)
    sized = size_positions(s, r, _cfg(rebalance_band=0.1))
    np.testing.assert_allclose(
        sized.turnover, np.abs(np.diff(sized.exposure, prepend=0.0)), rtol=1e-12
    )


def test_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="must match"):
        size_positions(np.zeros(10), np.zeros(11), _cfg())
