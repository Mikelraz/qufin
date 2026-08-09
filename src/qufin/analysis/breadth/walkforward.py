"""
Purged, embargoed walk-forward evaluation of the breadth signal.

The strategy is already causal end to end — the Kalman state, the HMM refits and
the vol estimate all condition on the past only — so the walk-forward is not
there to prevent look-ahead.  It is there to answer a different question: does
the signal work *out of sample in time*, or only on the stretch of history where
its defaults happened to be chosen?

Each fold scores the strategy over a contiguous test window that begins
``purge + embargo`` bars after the training data ends.  Because the filters
carry memory, the test-window statistics are computed from a run over the *full*
prefix (so the filters are warm and behave exactly as they would live), but only
the test-window bars are scored.  Cutting the series at the fold boundary
instead would restart every filter and measure warm-up noise rather than the
signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ..validation import Fold, TrialLedger, purged_walk_forward_splits
from ._types import TRADING_DAYS, BreadthConfig, PairPrices
from .backtest import BacktestPaths, run_backtest

__all__ = ["WalkForwardResult", "run_walk_forward"]


@dataclass(slots=True, frozen=True)
class WalkForwardResult:
    """
    Per-fold out-of-sample scores plus the pooled OOS return stream.

    Attributes
    ----------
    folds          One row per fold: window bounds, gross/net Sharpe, turnover.
    oos_net        Net returns over the union of all test windows, NaN elsewhere.
    oos_gross      Gross returns, same alignment.
    paths          The single full-sample run the folds were scored from.
    pooled_sharpe  Annualised Sharpe of the pooled OOS net stream — the headline
                   number, and the only one not contaminated by the choice of
                   defaults on the early sample.
    """

    folds: pl.DataFrame
    oos_net: NDArray[np.float64]
    oos_gross: NDArray[np.float64]
    paths: BacktestPaths
    pooled_sharpe: float

    def __str__(self) -> str:
        with pl.Config(tbl_rows=40, float_precision=4):
            return (
                f"Walk-forward: {self.folds.height} fold(s), "
                f"pooled OOS net Sharpe {self.pooled_sharpe:.3f}\n{self.folds}"
            )


def _fold_stats(returns: NDArray[np.float64]) -> tuple[float, float, float]:
    r = returns[np.isfinite(returns)]
    if r.size < 3:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(r)) * TRADING_DAYS
    sd = float(np.std(r, ddof=1)) * math.sqrt(TRADING_DAYS)
    return mean, sd, (mean / sd if sd > 0.0 else float("nan"))


def run_walk_forward(
    prices: PairPrices,
    config: BreadthConfig,
    *,
    ledger: TrialLedger | None = None,
    label: str = "",
) -> WalkForwardResult:
    """
    Score ``config`` over purged, embargoed walk-forward folds.

    Parameters
    ----------
    prices  Aligned pair.
    config  Run description; ``config.validation`` supplies the fold geometry.
    ledger  If given, the pooled OOS Sharpe is registered as one trial.  Pass
            the same ledger through every configuration you evaluate — that is
            what makes the deflated Sharpe in the final report honest.
    label   Human-readable tag stored with the ledger entry.

    Returns
    -------
    WalkForwardResult

    Raises
    ------
    ValueError
        If the sample cannot accommodate one fold under the configured
        train/purge/embargo/test geometry.
    """
    paths = run_backtest(prices, config)
    n = len(paths)
    cfg = config.validation

    # The regime model produces nothing before ``min_train``; starting folds
    # earlier would score warm-up bars as strategy performance.
    offset = config.regime.min_train + 1
    usable = n - offset
    if usable < cfg.train_size + cfg.embargo + cfg.test_size:
        raise ValueError(
            f"{usable} usable bars after the regime warm-up cannot accommodate a fold of "
            f"train={cfg.train_size} + embargo={cfg.embargo} + test={cfg.test_size}"
        )

    oos_net = np.full(n, np.nan)
    oos_gross = np.full(n, np.nan)
    rows: list[dict[str, object]] = []

    folds: list[Fold] = list(
        purged_walk_forward_splits(
            usable,
            train_size=cfg.train_size,
            test_size=cfg.test_size,
            step=cfg.step,
            embargo=cfg.embargo,
            purge=cfg.purge,
            expanding=cfg.expanding,
        )
    )

    for fold in folds:
        test = fold.test + offset
        net = np.where(paths.active[test], paths.net_return[test], np.nan)
        gross = np.where(paths.active[test], paths.gross_return[test], np.nan)
        oos_net[test] = net
        oos_gross[test] = gross

        net_ret, net_vol, net_sharpe = _fold_stats(net)
        _, _, gross_sharpe = _fold_stats(gross)
        rows.append(
            {
                "fold": fold.fold_id,
                "train_start": int(fold.train[0]) + offset if fold.train.size else None,
                "train_end": int(fold.train[-1]) + offset if fold.train.size else None,
                "test_start": int(test[0]),
                "test_end": int(test[-1]),
                "test_from": paths.prices.dates[int(test[0])],
                "test_to": paths.prices.dates[int(test[-1])],
                "n_active": int(np.sum(np.isfinite(net))),
                "gross_sharpe": gross_sharpe,
                "net_sharpe": net_sharpe,
                "net_ann_return": net_ret,
                "net_ann_vol": net_vol,
                "ann_turnover": float(np.nanmean(paths.positions.turnover[test]) * TRADING_DAYS),
                "mean_p_broad": float(np.nanmean(paths.regime.p_broad[test])),
                "gate_rate": float(np.mean(paths.signal.gate[test])),
            }
        )

    _, _, pooled = _fold_stats(oos_net)
    if ledger is not None:
        ledger.record(config.describe(), pooled, label=label)

    return WalkForwardResult(
        folds=pl.DataFrame(rows),
        oos_net=oos_net,
        oos_gross=oos_gross,
        paths=paths,
        pooled_sharpe=pooled,
    )
