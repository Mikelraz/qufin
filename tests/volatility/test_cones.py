"""Tests for realized-volatility cones."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.volatility import DEFAULT_QUANTILES, volatility_cone


def test_cone_shape_and_frame(spx_close: np.ndarray) -> None:
    cone = volatility_cone(spx_close)
    assert cone.grid.shape == (6, len(DEFAULT_QUANTILES))
    assert cone.current.shape[0] == 6
    frame = cone.as_frame()
    assert frame.height == 6
    assert "q05" in frame.columns and "q95" in frame.columns


def test_cone_quantiles_are_monotone(spx_close: np.ndarray) -> None:
    cone = volatility_cone(spx_close)
    assert (np.diff(cone.grid, axis=1) >= -1e-12).all()


def test_cone_narrows_with_horizon(spx_close: np.ndarray) -> None:
    cone = volatility_cone(spx_close)
    width = cone.grid[:, -1] - cone.grid[:, 0]
    assert width[0] > width[-1]


def test_cone_current_rank_in_unit_interval(spx_close: np.ndarray) -> None:
    cone = volatility_cone(spx_close)
    valid = cone.current_rank[np.isfinite(cone.current_rank)]
    assert valid.size > 0
    assert ((valid >= 0.0) & (valid <= 1.0)).all()


def test_cone_current_sits_inside_its_own_grid(spx_close: np.ndarray) -> None:
    cone = volatility_cone(spx_close)
    assert (cone.current >= cone.grid[:, 0] - 1e-12).all()
    assert (cone.current <= cone.grid[:, -1] + 1e-12).all()


def test_cone_rejects_short_series() -> None:
    with pytest.raises(ValueError, match="longest horizon"):
        volatility_cone(np.linspace(100.0, 110.0, 50))


def test_cone_rejects_unsorted_horizons(spx_close: np.ndarray) -> None:
    with pytest.raises(ValueError, match="ascending"):
        volatility_cone(spx_close, horizons=(21, 5, 63))


def test_cone_rejects_out_of_range_quantiles(spx_close: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        volatility_cone(spx_close, quantiles=(0.5, 1.5))
