"""
Breadth rotation: the equal-weight / cap-weight ratio as a tradeable signal.

Thesis under test
-----------------
``X_t = log(RSP_t / SPY_t)`` proxies market breadth.  Rising ``X`` means the
average stock is beating the mega-caps (broadening); falling ``X`` means index
performance is concentrating.  Two claims:

1. **Persistent regimes.**  Institutional rebalancing flows arrive in waves, so
   the trend component of ``X`` is tradeable.
2. **Reversion at the extremes.**  ``X`` mean-reverts from the edges of a
   locally-defined range.

Claim (2) is the fragile one and the harness is built to be able to reject it:
``X`` has drifted persistently for most of the last decade, so "buy the bottom
of the range" has been a standing bet against a trend.  See
:mod:`~qufin.analysis.breadth.diagnostics`.

Module map
----------
    _types       UniverseSpec (US_PAIR / UCITS_PAIR), all config dataclasses
    data         vendor-agnostic loading, parquet cache, validation, surrogate
    features     local linear trend Kalman filter, stretch ``z`` (filtered only)
    regime       expanding-window Gaussian HMM, label-switch-safe, online filter
    signal       gated trend / reversion blend
    sizing       spread vol targeting, fractional Kelly, no-trade band
    costs        commission, half-spread, TER differential, borrow
    backtest     composes the above into one non-anticipating run
    diagnostics  ADF / KPSS / Hurst / variance-ratio battery on ``X``
    walkforward  purged, embargoed out-of-sample evaluation
    report       gross-vs-net scorecard, by-year and by-regime breakdowns

Quick start
-----------
>>> from datetime import UTC, datetime
>>> from qufin.analysis.breadth import (
...     US_PAIR, BreadthConfig, load_pair, run_walk_forward, build_report,
...     memory_diagnostics,
... )
>>> from qufin.analysis.validation import TrialLedger
>>> prices = load_pair(                                    # doctest: +SKIP
...     US_PAIR,
...     start=datetime(2004, 1, 1, tzinfo=UTC),
...     end=datetime(2025, 1, 1, tzinfo=UTC),
...     cache_dir="~/.cache/qufin",
... )
>>> ledger = TrialLedger()                                 # doctest: +SKIP
>>> wf = run_walk_forward(prices, BreadthConfig(), ledger=ledger)   # doctest: +SKIP
>>> print(build_report(wf.paths, ledger=ledger,            # doctest: +SKIP
...                    diagnostics=memory_diagnostics(prices.log_ratio())))

Look-ahead
----------
Every state used for trading is *filtered*, never smoothed, and every model is
fit strictly before the bars it is applied to.  The invariants are enforced by
``tests/analysis/breadth/test_no_lookahead.py`` and by
:func:`features.assert_filtered_is_causal`; do not relax them to make a curve
look better.
"""

from ._types import (
    UCITS_PAIR,
    UNIVERSES,
    US_PAIR,
    BreadthConfig,
    KalmanConfig,
    PairPrices,
    RegimeConfig,
    SignalConfig,
    SizingConfig,
    UniverseSpec,
    ValidationConfig,
    effective_memory_bars,
)
from .backtest import BacktestPaths, run_backtest
from .costs import CostBreakdown, accrual_days, spread_costs
from .data import (
    PairValidation,
    align_pair,
    load_pair,
    load_symbol,
    synthetic_pair,
    validate_pair,
    yfinance_fetcher,
)
from .diagnostics import MemoryDiagnostics, memory_diagnostics
from .features import (
    TrendState,
    assert_filtered_is_causal,
    ewma_scale,
    local_linear_trend,
)
from .regime import RegimeFit, RegimePath, canonicalise, filtered_regime_path
from .report import BreadthReport, PerformanceStats, build_report, performance_stats
from .signal import SignalComponents, combine_signal
from .sizing import SizedPositions, size_positions, spread_returns
from .walkforward import WalkForwardResult, run_walk_forward

__all__ = [
    "BacktestPaths",
    "BreadthConfig",
    "BreadthReport",
    "CostBreakdown",
    "KalmanConfig",
    "MemoryDiagnostics",
    "PairPrices",
    "PairValidation",
    "PerformanceStats",
    "RegimeConfig",
    "RegimeFit",
    "RegimePath",
    "SignalComponents",
    "SignalConfig",
    "SizedPositions",
    "SizingConfig",
    "TrendState",
    "UCITS_PAIR",
    "UNIVERSES",
    "US_PAIR",
    "UniverseSpec",
    "ValidationConfig",
    "WalkForwardResult",
    "accrual_days",
    "align_pair",
    "assert_filtered_is_causal",
    "build_report",
    "canonicalise",
    "combine_signal",
    "effective_memory_bars",
    "ewma_scale",
    "filtered_regime_path",
    "load_pair",
    "load_symbol",
    "local_linear_trend",
    "memory_diagnostics",
    "performance_stats",
    "run_backtest",
    "run_walk_forward",
    "size_positions",
    "spread_costs",
    "spread_returns",
    "synthetic_pair",
    "validate_pair",
    "yfinance_fetcher",
]
