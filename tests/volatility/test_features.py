"""Tests for lag-safe volatility feature assembly.

The lag tests are the point of the module: a same-bar VIX reading is
mechanically correlated with the same bar's index return, so any feature frame
that leaks one into the other silently invalidates every backtest built on it.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from qufin.volatility import (
    embed_vrp,
    ex_ante_vrp,
    ex_post_vrp,
    join_on_bars,
    summarize,
    vol_structure_features,
)


def _same(a: object, b: object) -> bool:
    """Equality that treats NaN as equal to NaN, so warm-up regions compare."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def test_features_are_lagged_by_one_bar(vix_complex: pl.DataFrame) -> None:
    kwargs = {
        "timestamps": vix_complex["timestamp"],
        "near": vix_complex["^VIX"],
        "far": vix_complex["^VIX3M"],
    }
    now = vol_structure_features(**kwargs, lag=0)
    lagged = vol_structure_features(**kwargs, lag=1)

    assert lagged["timestamp"].to_list() == now["timestamp"].to_list()
    for col in now.columns:
        if col == "timestamp":
            continue
        assert lagged[col][0] is None
        shifted = lagged[col][1:].to_list()
        original = now[col][:-1].to_list()
        assert len(shifted) == len(original)
        assert all(_same(x, y) for x, y in zip(shifted, original, strict=True))


def test_lagged_near_is_yesterdays_vix(vix_complex: pl.DataFrame) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"], lag=1
    )
    vix = vix_complex["^VIX"].to_numpy()
    assert feats["vol_near"][5] == pytest.approx(vix[4])
    assert feats["vol_near"][5] != pytest.approx(vix[5])


def test_larger_lag_shifts_further(vix_complex: pl.DataFrame) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"], lag=3
    )
    vix = vix_complex["^VIX"].to_numpy()
    assert feats["vol_near"][10] == pytest.approx(vix[7])
    assert feats["vol_near"][:3].null_count() == 3


def test_features_rejects_negative_lag(vix_complex: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="lag must be non-negative"):
        vol_structure_features(
            vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"], lag=-1
        )


def test_features_include_vrp_when_close_supplied(
    vix_complex: pl.DataFrame, spx_close: np.ndarray
) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"],
        vix_complex["^VIX"],
        vix_complex["^VIX3M"],
        underlying_close=spx_close,
    )
    assert "vol_vrp" in feats.columns
    assert "vol_vrp_ratio" in feats.columns


def test_features_omit_vrp_without_close(vix_complex: pl.DataFrame) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"]
    )
    assert "vol_vrp" not in feats.columns


def test_features_reject_length_mismatch(vix_complex: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="timestamps length"):
        vol_structure_features(
            vix_complex["timestamp"][:10], vix_complex["^VIX"], vix_complex["^VIX3M"]
        )
    with pytest.raises(ValueError, match="underlying_close length"):
        vol_structure_features(
            vix_complex["timestamp"],
            vix_complex["^VIX"],
            vix_complex["^VIX3M"],
            underlying_close=np.ones(10),
        )


def test_embed_vrp_refuses_forward_looking(
    vix_complex: pl.DataFrame, spx_close: np.ndarray
) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"]
    )
    post = ex_post_vrp(vix_complex["^VIX"].to_numpy(), spx_close)
    with pytest.raises(ValueError, match="forward-looking"):
        embed_vrp(feats, post)


def test_embed_vrp_accepts_ex_ante(vix_complex: pl.DataFrame, spx_close: np.ndarray) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"]
    )
    ante = ex_ante_vrp(vix_complex["^VIX"].to_numpy(), spx_close)
    out = embed_vrp(feats, ante)
    assert "vol_vrp" in out.columns
    assert out.height == feats.height


def test_join_on_bars_never_picks_a_future_observation(vix_complex: pl.DataFrame) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"], lag=0
    )
    # Drop every other vol observation, so half the bars must fall back.
    sparse = feats.gather_every(2)
    bars = vix_complex.select("timestamp").with_columns(pl.lit(1.0).alias("close"))
    joined = join_on_bars(bars, sparse)

    assert joined.height == bars.height
    lookup = dict(zip(sparse["timestamp"].to_list(), sparse["vol_near"].to_list(), strict=True))
    for ts, got in zip(joined["timestamp"].to_list(), joined["vol_near"].to_list(), strict=True):
        earlier = [v for k, v in lookup.items() if k <= ts]
        assert got == (earlier[-1] if earlier else None)


def test_join_on_bars_requires_the_join_column(vix_complex: pl.DataFrame) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"]
    )
    with pytest.raises(ValueError, match="missing the join column"):
        join_on_bars(vix_complex.drop("timestamp"), feats)


def test_summarize_covers_numeric_columns(vix_complex: pl.DataFrame) -> None:
    feats = vol_structure_features(
        vix_complex["timestamp"], vix_complex["^VIX"], vix_complex["^VIX3M"]
    )
    stats = summarize(feats)
    assert "vol_state" not in stats["feature"].to_list()
    assert "vol_ratio" in stats["feature"].to_list()
    assert (stats["count"] > 0).all()
