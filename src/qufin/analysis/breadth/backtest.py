"""
End-to-end spread backtest: prices → features → regime → signal → size → costs.

One function, :func:`run_backtest`, composes the layers and returns every
intermediate series so the report can attribute the result rather than just
score it.  There is no execution model here on purpose — this is a research
harness for a daily close-to-close spread, and pretending to model intraday
fills would add precision the data cannot support.

Timing contract (asserted in ``tests/analysis/breadth/test_backtest.py``):

    features and signal at bar t  →  position set at the close of t
    position in force during t+1  →  multiplies the return of t+1

``SizedPositions.exposure`` already carries the lag, so ``exposure[t] * r[t]``
is the correct, non-anticipating P&L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ._types import BreadthConfig, PairPrices
from .costs import CostBreakdown, accrual_days, spread_costs
from .features import TrendState, local_linear_trend
from .regime import RegimePath, filtered_regime_path
from .signal import SignalComponents, combine_signal
from .sizing import SizedPositions, size_positions, spread_returns

__all__ = ["BacktestPaths", "run_backtest"]


@dataclass(slots=True, frozen=True)
class BacktestPaths:
    """
    Every series produced by one run, all aligned to ``prices.dates``.

    Attributes
    ----------
    gross_return  ``exposure_t * spread_return_t`` — before any friction.
    net_return    ``gross_return`` less the full cost breakdown.
    active        Mask of bars with a live position; metrics that would be
                  distorted by the warm-up (hit rate, mean holding) use it.
    """

    prices: PairPrices
    config: BreadthConfig
    log_ratio: NDArray[np.float64]
    spread_return: NDArray[np.float64]
    trend: TrendState
    regime: RegimePath
    signal: SignalComponents
    positions: SizedPositions
    costs: CostBreakdown
    gross_return: NDArray[np.float64]
    net_return: NDArray[np.float64]
    active: NDArray[np.bool_]

    def __len__(self) -> int:
        return int(self.log_ratio.shape[0])

    def to_frame(self) -> pl.DataFrame:
        """Long-format frame of the run — the artefact a notebook plots from."""
        return pl.DataFrame(
            {
                "date": self.prices.dates,
                "breadth": self.prices.breadth,
                "benchmark": self.prices.benchmark,
                "log_ratio": self.log_ratio,
                "level": self.trend.level,
                "slope": self.trend.slope,
                "sigma": self.trend.sigma,
                "z": self.trend.z,
                "p_broad": self.regime.p_broad,
                "signal": self.signal.signal,
                "trend_term": self.signal.trend,
                "reversion_term": self.signal.reversion,
                "gate": self.signal.gate,
                "target": self.positions.target,
                "exposure": self.positions.exposure,
                "spread_return": self.spread_return,
                "gross_return": self.gross_return,
                "net_return": self.net_return,
                "cost_total": self.costs.total,
                "cost_trading": self.costs.trading,
                "cost_ter": self.costs.ter,
                "cost_borrow": self.costs.borrow,
                "turnover": self.positions.turnover,
            }
        )


def run_backtest(prices: PairPrices, config: BreadthConfig) -> BacktestPaths:
    """
    Run the full pipeline over a loaded pair.

    Parameters
    ----------
    prices  Aligned pair, already validated by :func:`data.validate_pair`.
    config  Complete run description.

    Returns
    -------
    BacktestPaths

    Raises
    ------
    ValueError
        If the sample is too short for the regime model's ``min_train``.
    """
    x = prices.log_ratio()
    trend = local_linear_trend(x, config.kalman)
    regime = filtered_regime_path(x, config.regime)
    signal = combine_signal(regime.p_broad, trend.z, config.signal)

    r = spread_returns(prices.breadth, prices.benchmark)
    positions = size_positions(signal.signal, r, config.sizing)

    costs = spread_costs(positions.exposure, prices.universe, days=accrual_days(prices.dates))
    gross = positions.exposure * r
    net = gross - costs.total

    return BacktestPaths(
        prices=prices,
        config=config,
        log_ratio=x,
        spread_return=r,
        trend=trend,
        regime=regime,
        signal=signal,
        positions=positions,
        costs=costs,
        gross_return=gross,
        net_return=net,
        active=np.abs(positions.exposure) > 0.0,
    )
