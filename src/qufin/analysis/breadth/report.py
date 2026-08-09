"""
Performance reporting for the breadth study.

Every number is produced gross *and* net.  A strategy that works gross and dies
net is a finding about frictions, not a strategy, and reporting only the net
figure hides which of the four cost components killed it.

The breakdowns are the point of the report, not decoration:

* **by calendar year** — a signal whose entire lifetime P&L comes from 2020 is
  not a signal, and a single-line Sharpe cannot show that.
* **by HMM regime** — if the trend term works, the return must be concentrated
  in the high-conviction states; if it is uniform across regimes, the regime
  model is contributing nothing and the result comes from somewhere else.
* **against benchmarks** — buy-and-hold on each leg, and random-sign signals
  with matched turnover.  Beating zero is not the bar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ...portfolio.metrics import max_drawdown
from ..validation import (
    TrialLedger,
    deflated_sharpe_ratio,
    matched_turnover_random_signals,
    triple_barrier_labels,
)
from ._kernels import rebalance_band_kernel
from ._types import TRADING_DAYS
from .backtest import BacktestPaths
from .costs import accrual_days, spread_costs
from .diagnostics import MemoryDiagnostics

__all__ = ["BreadthReport", "PerformanceStats", "build_report", "performance_stats"]


@dataclass(slots=True, frozen=True)
class PerformanceStats:
    """Headline statistics for one return stream."""

    name: str
    n_obs: int
    ann_return: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    hit_rate: float
    turnover: float
    total_return: float

    def as_row(self) -> dict[str, object]:
        return {
            "stream": self.name,
            "n": self.n_obs,
            "ann_return": self.ann_return,
            "ann_vol": self.ann_vol,
            "sharpe": self.sharpe,
            "max_dd": self.max_drawdown,
            "hit_rate": self.hit_rate,
            "ann_turnover": self.turnover,
            "total_return": self.total_return,
        }


def performance_stats(
    returns: NDArray[np.float64],
    *,
    name: str,
    turnover: NDArray[np.float64] | None = None,
    periods_per_year: float = TRADING_DAYS,
) -> PerformanceStats:
    """
    Annualised statistics for a per-period return stream.

    NaNs are dropped rather than zero-filled: a warm-up bar with no position is
    genuinely not an observation of the strategy, and counting it as a zero
    return deflates the volatility and inflates the Sharpe.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = r.shape[0]
    if n == 0:
        nan = float("nan")
        return PerformanceStats(name, 0, nan, nan, nan, nan, nan, nan, nan)

    mean = float(np.mean(r))
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    ann_return = mean * periods_per_year
    ann_vol = sd * math.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0.0 else float("nan")
    traded = r[r != 0.0]
    hit = float(np.mean(traded > 0.0)) if traded.size else float("nan")
    turn = (
        float(np.nanmean(turnover) * periods_per_year)
        if turnover is not None and turnover.size
        else float("nan")
    )
    return PerformanceStats(
        name=name,
        n_obs=n,
        ann_return=ann_return,
        ann_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=max_drawdown(r),
        hit_rate=hit,
        turnover=turn,
        total_return=float(np.prod(1.0 + r) - 1.0),
    )


@dataclass(slots=True, frozen=True)
class BreadthReport:
    """
    Assembled scorecard for one backtest.

    Attributes
    ----------
    headline      Gross / net / benchmark rows.
    by_year       Net performance per calendar year, plus the year's mean
                  ``p_broad`` and gate rate for context.
    by_regime     Net performance split on the filtered regime probability.
    costs         Annualised drag by source.
    deflated      Deflated-Sharpe output for the net stream.
    random_bench  Distribution of matched-turnover random-sign Sharpes.
    label_quality Triple-barrier hit rate of the raw signal.
    diagnostics   Stationarity battery, if one was run.
    conclusion    Plain-language verdict — the sentence that decides whether the
                  signal lives.
    """

    headline: pl.DataFrame
    by_year: pl.DataFrame
    by_regime: pl.DataFrame
    costs: dict[str, float]
    deflated: dict[str, float]
    random_bench: dict[str, float]
    label_quality: dict[str, float]
    diagnostics: MemoryDiagnostics | None
    conclusion: str

    def __str__(self) -> str:
        with pl.Config(tbl_rows=40, tbl_cols=12, float_precision=4):
            blocks = [
                "═══ Breadth rotation — headline ═══",
                str(self.headline),
                "",
                "═══ Cost drag (annualised) ═══",
                "\n".join(f"  {k:<10} {v:+.4%}" for k, v in self.costs.items()),
                "",
                "═══ Net performance by calendar year ═══",
                str(self.by_year),
                "",
                "═══ Net performance by regime ═══",
                str(self.by_regime),
                "",
                "═══ Deflated Sharpe ═══",
                "\n".join(f"  {k:<22} {v:.4f}" for k, v in self.deflated.items()),
                "",
                "═══ Random-sign benchmark (matched turnover) ═══",
                "\n".join(f"  {k:<22} {v:.4f}" for k, v in self.random_bench.items()),
                "",
                "═══ Triple-barrier signal quality ═══",
                "\n".join(f"  {k:<22} {v:.4f}" for k, v in self.label_quality.items()),
            ]
            if self.diagnostics is not None:
                blocks += ["", "═══ Memory diagnostics ═══", str(self.diagnostics)]
            blocks += ["", "═══ Conclusion ═══", self.conclusion]
        return "\n".join(blocks)


def _year_of(dates: NDArray[np.datetime64]) -> NDArray[np.int64]:
    return dates.astype("datetime64[Y]").astype(np.int64) + 1970


def build_report(
    paths: BacktestPaths,
    *,
    ledger: TrialLedger,
    diagnostics: MemoryDiagnostics | None = None,
) -> BreadthReport:
    """
    Score a backtest against its benchmarks and deflate the result.

    Parameters
    ----------
    paths       Output of :func:`backtest.run_backtest`.
    ledger      Trial ledger for the deflation.  Passing an empty ledger is
                allowed but produces an undeflated number, which the conclusion
                flags rather than silently accepting.
    diagnostics Optional stationarity battery to fold into the conclusion.

    Returns
    -------
    BreadthReport
    """
    active = paths.active
    dates = paths.prices.dates
    gross = np.where(active, paths.gross_return, np.nan)
    net = np.where(active, paths.net_return, np.nan)

    leg_breadth = np.zeros_like(paths.spread_return)
    leg_breadth[1:] = paths.prices.breadth[1:] / paths.prices.breadth[:-1] - 1.0
    leg_bench = np.zeros_like(paths.spread_return)
    leg_bench[1:] = paths.prices.benchmark[1:] / paths.prices.benchmark[:-1] - 1.0

    rows = [
        performance_stats(gross, name="spread (gross)", turnover=paths.positions.turnover),
        performance_stats(net, name="spread (net)", turnover=paths.positions.turnover),
        performance_stats(
            np.where(active, leg_bench, np.nan),
            name=f"{paths.prices.universe.benchmark_symbol} B&H",
        ),
        performance_stats(
            np.where(active, leg_breadth, np.nan),
            name=f"{paths.prices.universe.breadth_symbol} B&H",
        ),
        performance_stats(
            np.where(active, paths.spread_return, np.nan), name="spread, always long"
        ),
    ]
    headline = pl.DataFrame([r.as_row() for r in rows])

    by_year = _by_year(paths, net, dates)
    by_regime = _by_regime(paths, net)
    costs = paths.costs.annualised()

    finite_net = net[np.isfinite(net)]
    if finite_net.size >= 3 and float(np.std(finite_net)) > 0.0:
        deflated = deflated_sharpe_ratio(
            finite_net,
            n_trials=max(ledger.n_trials, 1),
            trial_variance=ledger.variance(),
        )
    else:
        deflated = {"sharpe": float("nan"), "dsr": float("nan"), "n_trials": float(ledger.n_trials)}

    random_bench = _random_benchmark(paths)
    label_quality = _label_quality(paths)

    return BreadthReport(
        headline=headline,
        by_year=by_year,
        by_regime=by_regime,
        costs=costs,
        deflated=deflated,
        random_bench=random_bench,
        label_quality=label_quality,
        diagnostics=diagnostics,
        conclusion=_write_conclusion(
            rows=rows,
            deflated=deflated,
            random_bench=random_bench,
            by_year=by_year,
            costs=costs,
            ledger=ledger,
            diagnostics=diagnostics,
        ),
    )


def _by_year(
    paths: BacktestPaths, net: NDArray[np.float64], dates: NDArray[np.datetime64]
) -> pl.DataFrame:
    frame = pl.DataFrame(
        {
            "year": _year_of(dates),
            "net": net,
            "gross": np.where(paths.active, paths.gross_return, np.nan),
            "p_broad": paths.regime.p_broad,
            "gate": paths.signal.gate.astype(np.float64),
            "exposure": np.abs(paths.positions.exposure),
        }
    ).filter(pl.col("net").is_not_nan() & pl.col("net").is_not_null())
    if frame.is_empty():
        return frame

    return (
        frame.group_by("year")
        .agg(
            pl.len().alias("n"),
            (pl.col("net").mean() * TRADING_DAYS).alias("ann_return"),
            (pl.col("net").std() * math.sqrt(TRADING_DAYS)).alias("ann_vol"),
            (pl.col("gross").mean() * TRADING_DAYS).alias("ann_return_gross"),
            ((pl.col("net") > 0).mean()).alias("hit_rate"),
            pl.col("p_broad").mean().alias("mean_p_broad"),
            pl.col("gate").mean().alias("gate_rate"),
            pl.col("exposure").mean().alias("mean_gross_exposure"),
        )
        .with_columns(
            pl.when(pl.col("ann_vol") > 0)
            .then(pl.col("ann_return") / pl.col("ann_vol"))
            .otherwise(None)
            .alias("sharpe")
        )
        .sort("year")
    )


def _by_regime(paths: BacktestPaths, net: NDArray[np.float64]) -> pl.DataFrame:
    p = paths.regime.p_broad
    bucket = np.where(
        ~np.isfinite(p),
        "no model",
        np.where(p >= 0.7, "broadening", np.where(p <= 0.3, "narrowing", "uncertain")),
    )
    frame = pl.DataFrame({"regime": bucket, "net": net}).filter(
        pl.col("net").is_not_nan() & pl.col("net").is_not_null()
    )
    if frame.is_empty():
        return frame
    return (
        frame.group_by("regime")
        .agg(
            pl.len().alias("n"),
            (pl.col("net").mean() * TRADING_DAYS).alias("ann_return"),
            (pl.col("net").std() * math.sqrt(TRADING_DAYS)).alias("ann_vol"),
            ((pl.col("net") > 0).mean()).alias("hit_rate"),
        )
        .with_columns(
            pl.when(pl.col("ann_vol") > 0)
            .then(pl.col("ann_return") / pl.col("ann_vol"))
            .otherwise(None)
            .alias("sharpe")
        )
        .sort("regime")
    )


def _random_benchmark(paths: BacktestPaths) -> dict[str, float]:
    """
    Sharpe distribution of matched-turnover random-sign signals.

    The surrogates are sized with the *actual run's* volatility target and vol
    estimate, not by re-running the sizing rule on each one.  Letting the Kelly
    overlay adapt to a surrogate would flatten the book as soon as that
    surrogate started losing, so its Sharpe would be measured over a short,
    self-selected subset of bars and the null would be far too easy to beat.
    Holding the sizing path fixed isolates the one thing under test: whether the
    *direction* of the calls carries the result.
    """
    cfg = paths.config
    universe = paths.prices.universe
    days = accrual_days(paths.prices.dates)
    surrogates = matched_turnover_random_signals(
        paths.signal.signal,
        n_paths=cfg.validation.n_random_benchmarks,
        seed=cfg.validation.benchmark_seed,
    )

    scale = paths.positions.vol_target / paths.positions.sigma
    sharpes = np.full(surrogates.shape[0], np.nan)
    for i in range(surrogates.shape[0]):
        with np.errstate(invalid="ignore"):
            target = np.clip(
                surrogates[i] * scale, -cfg.sizing.max_leverage, cfg.sizing.max_leverage
            )
        held = rebalance_band_kernel(
            np.ascontiguousarray(np.where(np.isfinite(target), target, np.nan)),
            float(cfg.sizing.rebalance_band),
        )
        exposure = np.concatenate([[0.0], held[:-1]])
        costs = spread_costs(exposure, universe, days=days)
        r = (exposure * paths.spread_return - costs.total)[np.abs(exposure) > 0.0]
        if r.size > 2 and float(np.std(r, ddof=1)) > 0.0:
            sharpes[i] = float(np.mean(r) / np.std(r, ddof=1) * math.sqrt(TRADING_DAYS))

    clean = sharpes[np.isfinite(sharpes)]
    if clean.size == 0:
        return {"n_paths": 0.0}

    actual_r = paths.net_return[paths.active]
    actual = (
        float(np.mean(actual_r) / np.std(actual_r, ddof=1) * math.sqrt(TRADING_DAYS))
        if actual_r.size > 2 and float(np.std(actual_r, ddof=1)) > 0.0
        else float("nan")
    )
    return {
        "n_paths": float(clean.size),
        "actual_sharpe": actual,
        "random_mean": float(np.mean(clean)),
        "random_p95": float(np.quantile(clean, 0.95)),
        "percentile_of_actual": (
            float(np.mean(clean < actual)) if math.isfinite(actual) else float("nan")
        ),
    }


def _label_quality(paths: BacktestPaths) -> dict[str, float]:
    """Triple-barrier hit rate of the raw signal, independent of the sizing rule."""
    cfg = paths.config.validation
    log_spread = np.cumsum(np.concatenate([[0.0], paths.spread_return[1:]]))
    vol = paths.positions.sigma / math.sqrt(TRADING_DAYS)
    labels = triple_barrier_labels(
        log_spread,
        vol,
        horizon=cfg.barrier_horizon,
        upper_mult=cfg.barrier_upper,
        lower_mult=cfg.barrier_lower,
    )
    usable = labels.usable & (labels.label != 0)
    return {
        "horizon": float(cfg.barrier_horizon),
        "labelled_bars": float(np.sum(usable)),
        "share_upper": (
            float(np.mean(labels.label[usable] > 0)) if np.any(usable) else float("nan")
        ),
        "signal_hit_rate": labels.hit_rate(paths.signal.signal),
        "trend_only_hit_rate": labels.hit_rate(paths.signal.trend),
        "reversion_only_hit_rate": labels.hit_rate(paths.signal.reversion),
    }


def _write_conclusion(
    *,
    rows: list[PerformanceStats],
    deflated: dict[str, float],
    random_bench: dict[str, float],
    by_year: pl.DataFrame,
    costs: dict[str, float],
    ledger: TrialLedger,
    diagnostics: MemoryDiagnostics | None,
) -> str:
    """State the outcome in the terms the study was set up to decide."""
    stats = {r.name: r for r in rows}
    gross = stats["spread (gross)"]
    net = stats["spread (net)"]
    lines: list[str] = []

    lines.append(
        f"Gross Sharpe {gross.sharpe:.2f} → net Sharpe {net.sharpe:.2f} "
        f"after {costs['total']:+.2%}/yr of costs "
        f"(TER {costs['ter']:+.2%}, trading {costs['trading']:+.2%}, "
        f"borrow {costs['borrow']:+.2%})."
    )

    if math.isfinite(gross.sharpe) and math.isfinite(net.sharpe):
        if gross.sharpe > 0.3 and net.sharpe <= 0.0:
            lines.append(
                "The edge exists gross and is entirely consumed by frictions. "
                "This is a cost result, not a signal result: it does not become "
                "tradeable by tuning the signal."
            )
        elif gross.sharpe <= 0.0:
            lines.append(
                "There is no edge even gross of costs. The signal is falsified on "
                "this sample; the cost model is not the binding constraint."
            )

    dsr = deflated.get("dsr", float("nan"))
    if math.isfinite(dsr):
        if dsr < 0.5:
            lines.append(
                f"Deflated Sharpe probability {dsr:.2f} < 0.50 across {ledger.n_trials} "
                f"recorded trial(s): the realised Sharpe does not clear what this "
                f"search would be expected to produce from noise alone. Treat the "
                f"result as unproven."
            )
        elif dsr < 0.95:
            lines.append(
                f"Deflated Sharpe probability {dsr:.2f} over {ledger.n_trials} trial(s) — "
                f"suggestive but short of the 0.95 usually demanded before committing "
                f"capital."
            )
        else:
            lines.append(
                f"Deflated Sharpe probability {dsr:.2f} over {ledger.n_trials} trial(s), "
                f"which clears the conventional bar."
            )
    if ledger.n_trials <= 1:
        lines.append(
            "Only one configuration was recorded in the trial ledger, so the "
            "deflation term is inert — the number above is close to an undeflated "
            "PSR and should not be read as multiple-testing-adjusted."
        )

    pct = random_bench.get("percentile_of_actual", float("nan"))
    if math.isfinite(pct):
        lines.append(
            f"Against {int(random_bench.get('n_paths', 0))} matched-turnover random-sign "
            f"signals the strategy sits at the {pct:.0%} percentile "
            f"(random mean Sharpe {random_bench.get('random_mean', float('nan')):.2f}, "
            f"95th pct {random_bench.get('random_p95', float('nan')):.2f})."
        )
        if pct < 0.95:
            lines.append(
                "It does not separate from a random signal that trades as often — "
                "the direction of the calls is not carrying the result."
            )

    if not by_year.is_empty() and "ann_return" in by_year.columns:
        years = by_year.filter(pl.col("n") > 60)
        if years.height >= 3:
            returns = years["ann_return"].to_numpy()
            positive = int(np.sum(returns > 0.0))
            best = float(np.max(returns))
            total = float(np.sum(returns))
            lines.append(
                f"{positive}/{years.height} full years positive; the best single year "
                f"contributes {best / total:.0%} of the summed annual return."
                if abs(total) > 1e-9
                else f"{positive}/{years.height} full years positive."
            )

    if diagnostics is not None and not diagnostics.mean_reverting:
        lines.append(
            "The stationarity battery does not support the reversion claim on this "
            "sample — see the diagnostics block. Any reversion contribution should be "
            "read as an artefact until that changes."
        )

    return "\n".join(f"• {line}" for line in lines)
