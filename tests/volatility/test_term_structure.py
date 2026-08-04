"""Tests for volatility term-structure analytics."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qufin.volatility import (
    CurveState,
    VolCurve,
    constant_maturity,
    contango_ratio,
    curve_from_frame,
    curve_panel,
    curve_pca,
    curve_state,
    roll_yield,
    term_structure,
)


def test_contango_ratio_above_one_when_far_exceeds_near() -> None:
    near = np.array([15.0, 20.0, 25.0])
    far = np.array([18.0, 20.0, 22.0])
    r = contango_ratio(near, far)
    assert r[0] > 1.0
    assert r[1] == pytest.approx(1.0)
    assert r[2] < 1.0


def test_contango_ratio_nan_on_non_positive_near() -> None:
    r = contango_ratio(np.array([0.0, -1.0]), np.array([18.0, 18.0]))
    assert np.isnan(r).all()


def test_roll_yield_sign_follows_curve_shape() -> None:
    contango = roll_yield(np.array([15.0]), np.array([18.0]))
    backward = roll_yield(np.array([30.0]), np.array([25.0]))
    assert contango[0] < 0.0  # long vol bleeds in contango
    assert backward[0] > 0.0


def test_roll_yield_rejects_inverted_tenors() -> None:
    with pytest.raises(ValueError, match="must exceed"):
        roll_yield(np.array([15.0]), np.array([18.0]), near_days=93.0, far_days=30.0)


def test_curve_state_flat_band_suppresses_chatter() -> None:
    near = np.array([20.0, 20.0])
    far = np.array([20.1, 24.0])
    tight = curve_state(near, far, flat_band=0.0)
    banded = curve_state(near, far, flat_band=0.02)
    assert tight[0] is CurveState.CONTANGO
    assert banded[0] is CurveState.FLAT
    assert banded[1] is CurveState.CONTANGO


def test_term_structure_fields_agree(vix_complex: pl.DataFrame) -> None:
    ts = term_structure(vix_complex["^VIX"], vix_complex["^VIX3M"])
    near = vix_complex["^VIX"].to_numpy()
    far = vix_complex["^VIX3M"].to_numpy()
    assert ts.spread == pytest.approx(far - near)
    assert ts.ratio == pytest.approx(far / near)
    assert len(ts.state) == near.shape[0]
    assert ts.as_frame().height == near.shape[0]


def test_term_structure_inverts_when_level_spikes(vix_complex: pl.DataFrame) -> None:
    ts = term_structure(vix_complex["^VIX"], vix_complex["^VIX3M"])
    level = vix_complex["^VIX"].to_numpy()
    inverted = np.array([s is CurveState.BACKWARDATION for s in ts.state])
    assert inverted.any()
    assert level[inverted].mean() > level[~inverted].mean()


def test_constant_maturity_reproduces_grid_points(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    for j, t in enumerate(tenors):
        got = constant_maturity(levels, tenors, float(t))
        assert got == pytest.approx(levels[:, j])


def test_constant_maturity_interpolates_between_neighbours(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    cm45 = constant_maturity(levels, tenors, 45.0)
    lo = np.minimum(levels[:, 1], levels[:, 2])
    hi = np.maximum(levels[:, 1], levels[:, 2])
    assert (cm45 >= lo - 1e-9).all()
    assert (cm45 <= hi + 1e-9).all()


def test_constant_maturity_clamps_outside_grid(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    assert constant_maturity(levels, tenors, 1.0) == pytest.approx(levels[:, 0])
    assert constant_maturity(levels, tenors, 900.0) == pytest.approx(levels[:, -1])


def test_constant_maturity_variance_and_linear_differ(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    var_interp = constant_maturity(levels, tenors, 45.0, in_variance=True)
    lin_interp = constant_maturity(levels, tenors, 45.0, in_variance=False)
    assert not np.allclose(var_interp, lin_interp)


def test_curve_panel_orders_by_tenor(vix_complex: pl.DataFrame) -> None:
    shuffled = vix_complex.select(["timestamp", "^VIX6M", "^VIX", "^VIX3M", "^VIX9D"])
    tenors, levels = curve_panel(shuffled)
    assert (np.diff(tenors) > 0).all()
    assert levels[:, 0] == pytest.approx(vix_complex["^VIX9D"].to_numpy())


def test_curve_panel_requires_known_or_explicit_tenors() -> None:
    frame = pl.DataFrame({"MYVOL_1M": [10.0, 11.0], "MYVOL_3M": [12.0, 13.0]})
    with pytest.raises(ValueError, match="no known volatility-index columns"):
        curve_panel(frame)
    with pytest.raises(ValueError, match="no default tenor"):
        curve_panel(frame, ["MYVOL_1M", "MYVOL_3M"])
    tenors, levels = curve_panel(frame, ["MYVOL_1M", "MYVOL_3M"], tenors=[30.0, 93.0])
    assert tenors == pytest.approx([30.0, 93.0])
    assert levels.shape == (2, 2)


def test_curve_panel_rejects_a_degenerate_single_tenor() -> None:
    frame = pl.DataFrame({"^VIX": [18.0, 19.0]})
    with pytest.raises(ValueError, match="at least 2 tenors"):
        curve_panel(frame)


def test_curve_from_frame_latest_row(vix_complex: pl.DataFrame) -> None:
    curve = curve_from_frame(vix_complex)
    assert curve.levels[1] == pytest.approx(vix_complex["^VIX"][-1])
    assert curve.as_of is not None
    assert curve.as_frame().height == 4


def test_vol_curve_interpolates_to_grid_values() -> None:
    curve = VolCurve(tenors=np.array([9.0, 30.0, 93.0]), levels=np.array([16.0, 18.0, 20.0]))
    assert curve.interpolate(30.0) == pytest.approx(18.0)
    assert curve.interpolate(9.0) == pytest.approx(16.0)
    assert curve.interpolate(1.0) == pytest.approx(16.0)  # clamped, not extrapolated
    assert curve.interpolate(500.0) == pytest.approx(20.0)


def test_vol_curve_interpolation_is_bracketed() -> None:
    curve = VolCurve(tenors=np.array([30.0, 93.0]), levels=np.array([18.0, 22.0]))
    mid = curve.interpolate(60.0)
    assert 18.0 < mid < 22.0


def test_vol_curve_slope_matches_ratio() -> None:
    curve = VolCurve(tenors=np.array([30.0, 93.0]), levels=np.array([18.0, 22.0]))
    assert curve.slope() == pytest.approx(22.0 / 18.0)


def test_vol_curve_rejects_unsorted_tenors() -> None:
    with pytest.raises(ValueError, match="ascending"):
        VolCurve(tenors=np.array([93.0, 30.0]), levels=np.array([22.0, 18.0]))


def test_curve_pca_level_factor_dominates(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    pca = curve_pca(levels, tenors)
    assert pca.explained_variance_ratio[0] > 0.8
    assert pca.explained_variance_ratio.sum() <= 1.0 + 1e-9
    # The level factor loads with a consistent sign across the curve.
    assert np.all(pca.components[0] > 0.0)


def test_curve_pca_components_are_orthonormal(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    pca = curve_pca(levels, tenors)
    gram = pca.components @ pca.components.T
    assert gram == pytest.approx(np.eye(3), abs=1e-9)


def test_curve_pca_preserves_row_alignment(vix_complex: pl.DataFrame) -> None:
    tenors, levels = curve_panel(vix_complex)
    dirty = levels.copy()
    dirty[5] = np.nan
    pca = curve_pca(dirty, tenors)
    assert pca.scores.shape[0] == dirty.shape[0]
    assert np.isnan(pca.scores[5]).all()
    assert np.isfinite(pca.scores[6]).all()
    assert pca.factor(0).shape[0] == dirty.shape[0]


def test_curve_pca_rejects_too_few_observations() -> None:
    tenors = np.array([9.0, 30.0, 93.0, 186.0])
    with pytest.raises(ValueError, match="more complete observations"):
        curve_pca(np.ones((3, 4)), tenors)
