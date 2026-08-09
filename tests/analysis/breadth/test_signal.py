"""Signal combination: clipping, gating and warm-up handling."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import SignalConfig, combine_signal


def _cfg(**kw: float) -> SignalConfig:
    base = {"w_trend": 1.0, "w_revert": 0.5, "gate_threshold": 1.5, "tanh_scale": 1.0}
    base.update(kw)
    return SignalConfig(**base)  # type: ignore[arg-type]


def test_signal_is_clipped_to_the_unit_interval() -> None:
    p = np.array([0.0, 0.5, 1.0, 1.0, 0.0])
    z = np.array([5.0, 0.0, -5.0, 5.0, -5.0])
    out = combine_signal(p, z, _cfg(w_trend=3.0, w_revert=3.0))
    assert out.signal.min() >= -1.0
    assert out.signal.max() <= 1.0
    # Both extremes are actually reached, so the clip is doing work.
    assert out.signal.max() == pytest.approx(1.0)
    assert out.signal.min() == pytest.approx(-1.0)


def test_reversion_is_silent_below_the_gate() -> None:
    p = np.full(5, 0.5)
    z = np.array([0.0, 0.5, 1.0, 1.49, -1.49])
    out = combine_signal(p, z, _cfg())
    assert not out.gate.any()
    np.testing.assert_allclose(out.reversion, 0.0)
    np.testing.assert_allclose(out.signal, 0.0)


def test_reversion_activates_exactly_at_the_threshold() -> None:
    p = np.full(4, 0.5)
    z = np.array([1.4999, 1.5, -1.5, -1.4999])
    out = combine_signal(p, z, _cfg())
    np.testing.assert_array_equal(out.gate, [False, True, True, False])


def test_reversion_leans_against_the_stretch() -> None:
    p = np.full(2, 0.5)  # trend term is exactly zero
    z = np.array([2.0, -2.0])
    out = combine_signal(p, z, _cfg())
    # Stretched high ⇒ short breadth; stretched low ⇒ long breadth.
    assert out.signal[0] < 0.0
    assert out.signal[1] > 0.0
    assert out.signal[0] == pytest.approx(-0.5 * np.tanh(2.0))


def test_trend_term_maps_probability_to_a_signed_signal() -> None:
    p = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    z = np.zeros(5)
    out = combine_signal(p, z, _cfg(w_revert=0.0))
    np.testing.assert_allclose(out.signal, [-1.0, -0.5, 0.0, 0.5, 1.0])


def test_zero_revert_weight_isolates_the_trend_claim() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.0, 1.0, size=200)
    z = rng.normal(0.0, 2.0, size=200)
    out = combine_signal(p, z, _cfg(w_revert=0.0))
    np.testing.assert_allclose(out.reversion, 0.0)
    np.testing.assert_allclose(out.signal, np.clip(2.0 * p - 1.0, -1.0, 1.0))


def test_warmup_bars_are_flat_not_neutral_probability() -> None:
    p = np.array([np.nan, 0.9, 0.9, np.nan])
    z = np.array([0.0, np.nan, 2.0, np.nan])
    out = combine_signal(p, z, _cfg())
    np.testing.assert_array_equal(out.valid, [False, False, True, False])
    assert out.signal[0] == 0.0
    assert out.signal[1] == 0.0  # valid p but missing z ⇒ still flat
    assert out.signal[3] == 0.0
    assert out.signal[2] != 0.0


def test_gate_rate_counts_only_usable_bars() -> None:
    p = np.array([np.nan, 0.5, 0.5, 0.5])
    z = np.array([9.0, 2.0, 0.0, 0.0])
    out = combine_signal(p, z, _cfg())
    assert out.gate_rate == pytest.approx(1.0 / 3.0)


def test_rejects_mismatched_or_out_of_range_inputs() -> None:
    with pytest.raises(ValueError, match="same shape"):
        combine_signal(np.zeros(3), np.zeros(4), _cfg())
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        combine_signal(np.array([1.5, 0.5]), np.zeros(2), _cfg())
