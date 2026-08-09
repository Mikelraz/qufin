"""
Quantitative analysis tools.

Factors
-------
    momentum             time-series momentum (Moskowitz-Ooi-Pedersen) and
                         cross-sectional momentum (Jegadeesh-Titman)

Screening
---------
    cointegration_screen rank a universe's pairs by cointegration significance

Studies
-------
    breadth              equal-weight vs cap-weight (RSP/SPY) breadth rotation:
                         Kalman trend + HMM regime signal with a full
                         falsification harness.  See ``docs/breadth_rotation.md``.

Validation
----------
    validation           purged/embargoed walk-forward splits, triple-barrier
                         labelling, deflated Sharpe ratio and a trial ledger.
                         Strategy-agnostic — use it on anything in the toolkit.
"""

from . import breadth
from .cointegration_screen import PairScreenResult, screen_pairs
from .momentum import (
    MomentumFactorResult,
    cross_sectional_momentum,
    time_series_momentum,
    trailing_return,
    volatility_scaled_signal,
)
from .validation import (
    Fold,
    TrialLedger,
    TripleBarrierResult,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    matched_turnover_random_signals,
    probabilistic_sharpe_ratio,
    purged_walk_forward_splits,
    triple_barrier_labels,
)

__all__ = [
    "MomentumFactorResult",
    "cross_sectional_momentum",
    "time_series_momentum",
    "trailing_return",
    "volatility_scaled_signal",
    "PairScreenResult",
    "screen_pairs",
    "breadth",
    "Fold",
    "TrialLedger",
    "TripleBarrierResult",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "matched_turnover_random_signals",
    "probabilistic_sharpe_ratio",
    "purged_walk_forward_splits",
    "triple_barrier_labels",
]
