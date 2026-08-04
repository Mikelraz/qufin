"""
Volatility-structure subpackage — implied term structure, regimes, and the
variance risk premium.

Complements the *realized* volatility machinery in :mod:`qufin.timeseries`
(``realized``, ``garch``) with the *implied* side: the shape of the volatility
curve, where the level sits in its own history, and the wedge between what
options charged and what the underlying delivered.

Layout
------
    _types           Result containers, tenor table, unit conventions
    _kernels         numba-jitted hot loops (rolling rank, forward realized vol)
    term_structure   Slope, contango/backwardation, roll yield, constant
                     maturity interpolation, curve PCA
    regime           Trailing percentile / z-score, compression, regime labels
    vrp              Variance risk premium, ex-ante (tradeable) and ex-post
    cones            Realized-volatility cones by horizon
    features         Lag-safe feature frames for backtests
    data/            Vendor loaders (yfinance Cboe index history)

Quick start
-----------
    from qufin.volatility import term_structure, vol_regime
    from qufin.volatility.data import load_vol_complex

    vix = load_vol_complex(("^VIX", "^VIX3M"), period="10y")

    ts = term_structure(vix["^VIX"], vix["^VIX3M"])
    ts.ratio[-1]        # > 1 = contango
    ts.roll_yield[-1]   # annualised carry of a long-vol position
    ts.state[-1]        # CurveState.CONTANGO | BACKWARDATION | FLAT

    reg = vol_regime(vix["^VIX"], window=252)
    reg.percentile[-1]  # where today's VIX sits in the last year
    reg.state[-1]       # VolRegime.COMPRESSED | NORMAL | ELEVATED | STRESSED

Full curve work needs three or more tenors:

    from qufin.volatility import curve_panel, curve_pca, constant_maturity

    vix = load_vol_complex(period="10y")          # 9D / 30D / 3M / 6M
    tenors, levels = curve_panel(vix)
    cm45 = constant_maturity(levels, tenors, 45.0)
    pca = curve_pca(levels, tenors)
    pca.explained_variance_ratio                  # level / slope / curvature

Building features for a backtest
--------------------------------
Implied volatility indices are computed from option prices that move with spot,
so a same-bar VIX reading is mechanically correlated with the same bar's index
return and must never be joined onto it directly. Use
:func:`~qufin.volatility.features.vol_structure_features`, which lags every
derived column:

    from qufin.volatility import vol_structure_features, join_on_bars

    feats = vol_structure_features(
        vix["timestamp"], vix["^VIX"], vix["^VIX3M"],
        underlying_close=spy_close, lag=1,
    )
    enriched = join_on_bars(spy_bars.data, feats)
"""

from __future__ import annotations

from ._types import (
    DAYS_PER_YEAR,
    VIX_TENORS,
    CurvePCAResult,
    CurveState,
    TermStructureResult,
    VolConeResult,
    VolCurve,
    VolRegime,
    VolRegimeResult,
    VRPResult,
)
from .cones import DEFAULT_HORIZONS, DEFAULT_QUANTILES, volatility_cone
from .features import embed_vrp, join_on_bars, summarize, vol_structure_features
from .regime import (
    classify_regime,
    compression_score,
    rolling_percentile,
    rolling_zscore,
    vol_regime,
)
from .term_structure import (
    constant_maturity,
    contango_ratio,
    curve_from_frame,
    curve_panel,
    curve_pca,
    curve_state,
    roll_yield,
    term_structure,
)
from .vrp import (
    ex_ante_vrp,
    ex_post_vrp,
    forward_realized_vol,
    log_returns,
    trailing_realized_vol,
    variance_risk_premium,
)

__all__ = [
    # Result types and constants
    "CurvePCAResult",
    "CurveState",
    "DAYS_PER_YEAR",
    "TermStructureResult",
    "VIX_TENORS",
    "VRPResult",
    "VolConeResult",
    "VolCurve",
    "VolRegime",
    "VolRegimeResult",
    # Term structure
    "constant_maturity",
    "contango_ratio",
    "curve_from_frame",
    "curve_panel",
    "curve_pca",
    "curve_state",
    "roll_yield",
    "term_structure",
    # Regime
    "classify_regime",
    "compression_score",
    "rolling_percentile",
    "rolling_zscore",
    "vol_regime",
    # Variance risk premium
    "ex_ante_vrp",
    "ex_post_vrp",
    "forward_realized_vol",
    "log_returns",
    "trailing_realized_vol",
    "variance_risk_premium",
    # Cones
    "DEFAULT_HORIZONS",
    "DEFAULT_QUANTILES",
    "volatility_cone",
    # Features
    "embed_vrp",
    "join_on_bars",
    "summarize",
    "vol_structure_features",
]
