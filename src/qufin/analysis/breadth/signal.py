"""
Trend / reversion signal combination.

    s_t = clip(w_trend * (2 p_broad_t - 1) - w_revert * g_t * tanh(z_t / k), -1, 1)
    g_t = 1 if |z_t| >= gate_threshold else 0

The gate is a hard switch, not a soft weighting.  Two reasons:

*Attribution.*  The thesis makes two separable claims — persistent regimes, and
reversion at the extremes.  A soft blend evaluates their sum and cannot say
which one carried the result.  With a hard gate, the fraction of bars where
``g_t = 1`` is observable, and the harness can rerun with ``w_revert = 0`` to
price the reversion term's marginal contribution directly.

*Failure containment.*  Claim (2) is the fragile one.  The log ratio has drifted
persistently for most of the last decade, so an ungated reversion term is a
standing bet against the trend on every single bar — it does not wait for an
extreme, it fades the drift continuously and bleeds. The gate confines the fade
to the tail where the claim is actually being made.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._types import SignalConfig

__all__ = ["SignalComponents", "combine_signal"]


@dataclass(slots=True, frozen=True)
class SignalComponents:
    """
    Decomposed signal, all arrays shape ``(T,)``.

    Attributes
    ----------
    signal      Final clipped signal in ``[-1, 1]``.  Exactly 0 where either
                input is unavailable (warm-up), never 0.5-by-default.
    trend       ``w_trend * (2 p_broad - 1)`` before clipping.
    reversion   ``-w_revert * gate * tanh(z / k)`` before clipping.
    gate        Boolean mask of bars where the reversion term is live.
    valid       Bars where both ``p_broad`` and ``z`` were finite.
    """

    signal: NDArray[np.float64]
    trend: NDArray[np.float64]
    reversion: NDArray[np.float64]
    gate: NDArray[np.bool_]
    valid: NDArray[np.bool_]

    @property
    def gate_rate(self) -> float:
        """Fraction of usable bars on which the reversion term was live."""
        n = int(np.sum(self.valid))
        return float(np.sum(self.gate & self.valid) / n) if n else float("nan")

    def __len__(self) -> int:
        return int(self.signal.shape[0])


def combine_signal(
    p_broad: NDArray[np.float64],
    z: NDArray[np.float64],
    config: SignalConfig,
) -> SignalComponents:
    """
    Blend the regime probability and the stretch into a position signal.

    Parameters
    ----------
    p_broad  Filtered ``P(broadening)``, in ``[0, 1]``; NaN where unavailable.
    z        Stretch of the log ratio above its local level, in σ units; NaN
             during the filter warm-up.
    config   Weights, gate threshold and tanh scale.

    Returns
    -------
    SignalComponents

    Notes
    -----
    A bar with a valid ``p_broad`` but NaN ``z`` is *not* usable: the gate is
    undefined there, so the whole bar is treated as flat.  Falling back to "just
    use the trend term" would quietly change the strategy during every warm-up
    window and make fold results incomparable.
    """
    p = np.asarray(p_broad, dtype=np.float64)
    zz = np.asarray(z, dtype=np.float64)
    if p.shape != zz.shape:
        raise ValueError(f"p_broad {p.shape} and z {zz.shape} must have the same shape")
    if p.ndim != 1:
        raise ValueError(f"expected 1-D inputs, got shape {p.shape}")

    finite = np.isfinite(p) & np.isfinite(zz)
    if np.any(finite & ((p < 0.0) | (p > 1.0))):
        raise ValueError("p_broad must lie in [0, 1] wherever it is finite")

    p_safe = np.where(finite, p, 0.5)
    z_safe = np.where(finite, zz, 0.0)

    trend = config.w_trend * (2.0 * p_safe - 1.0)
    gate = finite & (np.abs(z_safe) >= config.gate_threshold)
    reversion = -config.w_revert * np.where(gate, np.tanh(z_safe / config.tanh_scale), 0.0)

    signal = np.clip(trend + reversion, -1.0, 1.0)
    signal = np.where(finite, signal, 0.0)

    return SignalComponents(
        signal=signal,
        trend=np.where(finite, trend, 0.0),
        reversion=reversion,
        gate=gate,
        valid=finite,
    )
