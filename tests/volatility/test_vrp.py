"""Tests for the variance risk premium, including its look-ahead guardrails."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.volatility import (
    ex_ante_vrp,
    ex_post_vrp,
    forward_realized_vol,
    log_returns,
    trailing_realized_vol,
    variance_risk_premium,
)


def test_log_returns_align_with_prices(spx_close: np.ndarray) -> None:
    r = log_returns(spx_close)
    assert r.shape[0] == spx_close.shape[0]
    assert np.isnan(r[0])
    assert r[1] == pytest.approx(np.log(spx_close[1] / spx_close[0]))


def test_trailing_realized_vol_matches_manual_window(spx_close: np.ndarray) -> None:
    rv = trailing_realized_vol(spx_close, window=21)
    r = log_returns(spx_close)
    manual = np.sqrt(np.mean(r[80 - 20 : 81] ** 2)) * np.sqrt(252.0)
    assert rv[80] == pytest.approx(manual)


def test_trailing_realized_vol_uses_only_the_past(spx_close: np.ndarray) -> None:
    truncated = trailing_realized_vol(spx_close[:400], window=21)
    full = trailing_realized_vol(spx_close, window=21)
    assert truncated == pytest.approx(full[:400], nan_ok=True)


def test_forward_realized_vol_uses_only_the_future(spx_close: np.ndarray) -> None:
    fwd = forward_realized_vol(spx_close, horizon=21)
    r = log_returns(spx_close)
    manual = np.sqrt(np.mean(r[101:122] ** 2)) * np.sqrt(252.0)
    assert fwd[100] == pytest.approx(manual)
    assert np.isnan(fwd[-21:]).all()


def test_variance_risk_premium_is_positive_when_implied_exceeds_realized() -> None:
    res = variance_risk_premium(np.array([20.0]), np.array([0.12]))
    assert res.premium[0] == pytest.approx(0.20**2 - 0.12**2)
    assert res.ratio[0] == pytest.approx(0.20 / 0.12)
    assert res.in_variance
    assert not res.forward_looking


def test_variance_risk_premium_in_vol_units() -> None:
    res = variance_risk_premium(np.array([20.0]), np.array([0.12]), in_variance=False)
    assert res.premium[0] == pytest.approx(0.08)


def test_variance_risk_premium_rejects_bad_scale() -> None:
    with pytest.raises(ValueError, match="scales must be positive"):
        variance_risk_premium(np.array([20.0]), np.array([0.12]), implied_scale=0.0)


def test_ex_ante_vrp_is_not_flagged_forward_looking(
    vix_series: np.ndarray, spx_close: np.ndarray
) -> None:
    res = ex_ante_vrp(vix_series, spx_close, window=21)
    assert not res.forward_looking
    assert res.premium.shape[0] == vix_series.shape[0]


def test_ex_ante_vrp_depends_only_on_past_prices(
    vix_series: np.ndarray, spx_close: np.ndarray
) -> None:
    cut = 500
    full = ex_ante_vrp(vix_series, spx_close, window=21)
    partial = ex_ante_vrp(vix_series[:cut], spx_close[:cut], window=21)
    assert partial.premium == pytest.approx(full.premium[:cut], nan_ok=True)


def test_ex_post_vrp_is_flagged_and_truncated(
    vix_series: np.ndarray, spx_close: np.ndarray
) -> None:
    res = ex_post_vrp(vix_series, spx_close, horizon=21)
    assert res.forward_looking
    assert np.isnan(res.premium[-21:]).all()


def test_ex_post_and_ex_ante_differ(vix_series: np.ndarray, spx_close: np.ndarray) -> None:
    ante = ex_ante_vrp(vix_series, spx_close, window=21)
    post = ex_post_vrp(vix_series, spx_close, horizon=21)
    both = np.isfinite(ante.premium) & np.isfinite(post.premium)
    assert both.any()
    assert not np.allclose(ante.premium[both], post.premium[both])


def test_vrp_rejects_length_mismatch(spx_close: np.ndarray) -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        ex_ante_vrp(np.ones(10), spx_close)


def test_vrp_frame_round_trip(vix_series: np.ndarray, spx_close: np.ndarray) -> None:
    res = ex_ante_vrp(vix_series, spx_close)
    frame = res.as_frame()
    assert frame.height == vix_series.shape[0]
    assert set(frame.columns) == {"implied", "realized", "premium", "ratio"}
