"""
Configuration and result containers for the breadth-rotation study.

Every knob the research harness exposes lives here so a run is fully described
by one :class:`BreadthConfig` value.  The defaults encode the *pre-registered*
parameterisation — they were chosen from first principles (filter half-lives
tied to a quarter, gate at 1.5σ, quarter-Kelly) rather than fitted, and the
validation harness counts every deviation as a trial (see
:mod:`qufin.analysis.validation`).

Sign convention
---------------
Throughout the package the *breadth* leg is the equal-weight fund and the
*benchmark* leg is the cap-weight fund.  ``X = log(breadth / benchmark)`` rises
when the average stock beats the mega-caps.  A positive signal means long
breadth: long equal-weight, short cap-weight, dollar-neutral.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

TRADING_DAYS: float = 252.0
CALENDAR_DAYS: float = 365.0


@dataclass(slots=True, frozen=True)
class UniverseSpec:
    """
    One tradeable equal-weight / cap-weight pair and its frictions.

    Attributes
    ----------
    name                Short identifier used in cache keys and reports.
    breadth_symbol      Equal-weight fund ticker (the long leg of a +1 signal).
    benchmark_symbol    Cap-weight fund ticker (the short leg of a +1 signal).
    breadth_ter         Annual expense ratio of the equal-weight fund, decimal.
    benchmark_ter       Annual expense ratio of the cap-weight fund, decimal.
    commission_bps      Round-trip-free commission per leg per trade, on the
                        notional *traded* (not held), in basis points.
    half_spread_bps     Half the quoted bid/ask spread per leg, in basis points.
                        Charged on traded notional alongside the commission.
    breadth_borrow_bps  Annual stock-borrow rate on a short equal-weight leg.
    benchmark_borrow_bps Annual stock-borrow rate on a short cap-weight leg.
    currency            Informational; the two legs must share it.

    Notes
    -----
    The TER pair is the structural part: the equal-weight fund is always the
    more expensive one, so being long breadth carries a permanent
    ``breadth_ter - benchmark_ter`` drag.  For the US pair that is ~11bp/year,
    for the UCITS pair ~13bp/year — of the same order as the gross edge the
    signal is being asked to produce, which is why it is modelled explicitly
    rather than folded into a single "cost" number.
    """

    name: str
    breadth_symbol: str
    benchmark_symbol: str
    breadth_ter: float
    benchmark_ter: float
    commission_bps: float
    half_spread_bps: float
    breadth_borrow_bps: float
    benchmark_borrow_bps: float
    currency: str = "USD"

    def __post_init__(self) -> None:
        if self.breadth_symbol == self.benchmark_symbol:
            raise ValueError("breadth and benchmark symbols must differ")
        for name in ("breadth_ter", "benchmark_ter", "commission_bps", "half_spread_bps"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def ter_drag(self) -> float:
        """Annual expense-ratio headwind carried by a fully-long-breadth spread."""
        return self.breadth_ter - self.benchmark_ter


#: US-listed pair.  Invesco S&P 500 Equal Weight (RSP, 0.20%) vs SPDR S&P 500
#: (SPY, 0.0945%).  Both are deeply liquid; a half-spread of 1bp on RSP and
#: sub-bp on SPY is conservative, and 0.5bp of commission approximates a retail
#: per-share schedule on a $100k clip.
US_PAIR: UniverseSpec = UniverseSpec(
    name="us",
    breadth_symbol="RSP",
    benchmark_symbol="SPY",
    breadth_ter=0.0020,
    benchmark_ter=0.000945,
    commission_bps=0.5,
    half_spread_bps=1.0,
    breadth_borrow_bps=50.0,
    benchmark_borrow_bps=30.0,
)

#: UCITS pair reachable from an EU retail account.  Xtrackers S&P 500 Equal
#: Weight UCITS (XDEW, 0.20%) vs iShares Core S&P 500 UCITS (CSPX, 0.07%).
#: Spreads are materially worse than the US listings and borrow on a small
#: equal-weight UCITS fund is both expensive and unreliable — the defaults are
#: deliberately pessimistic.
UCITS_PAIR: UniverseSpec = UniverseSpec(
    name="ucits",
    breadth_symbol="XDEW",
    benchmark_symbol="CSPX",
    breadth_ter=0.0020,
    benchmark_ter=0.0007,
    commission_bps=2.0,
    half_spread_bps=7.5,
    breadth_borrow_bps=150.0,
    benchmark_borrow_bps=40.0,
)

UNIVERSES: dict[str, UniverseSpec] = {US_PAIR.name: US_PAIR, UCITS_PAIR.name: UCITS_PAIR}


@dataclass(slots=True, frozen=True)
class KalmanConfig:
    """
    Local linear trend filter hyperparameters.

    The state is ``[level, slope]`` with ``F = [[1, 1], [0, 1]]`` and a scalar
    observation of the log ratio.

    The defaults are derived, not fitted.  ``r_obs`` is set to the variance of a
    daily move in ``X`` (~45bp), i.e. one day of noise is treated as noise.  The
    signal-to-noise ratio ``q_level / r_obs`` then fixes the filter's steady-state
    gain, and it is chosen so the level's half-life is one quarter (~63 bars) —
    the horizon over which a breadth regime is claimed to persist.  Tracking any
    faster makes the level chase daily noise and leaves nothing for ``z`` to
    measure; any slower and the "local" level is a multi-year average.
    ``q_slope`` is two orders of magnitude below ``q_level``, so the trend
    component turns over on a multi-year scale rather than a quarterly one.

    ``diffuse_var`` is the initial state variance — large enough that the first
    few observations dominate the prior (diffuse initialisation) without
    destroying conditioning.  ``sigma_halflife`` is the EWMA half-life used for
    the residual scale, and ``sigma_min_periods`` is the warm-up before ``z`` is
    considered usable.
    """

    q_level: float = 1e-11
    q_slope: float = 1e-13
    r_obs: float = 2e-5
    diffuse_var: float = 1e4
    sigma_halflife: int = 63
    sigma_min_periods: int = 126

    def __post_init__(self) -> None:
        for name in ("q_level", "q_slope", "r_obs", "diffuse_var"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be strictly positive")
        if self.sigma_halflife < 1:
            raise ValueError("sigma_halflife must be >= 1")
        if self.sigma_min_periods < 1:
            raise ValueError("sigma_min_periods must be >= 1")


@dataclass(slots=True, frozen=True)
class RegimeConfig:
    """
    Expanding-window Gaussian-HMM settings.

    ``min_train`` bars of ``ΔX`` are required before the first fit; thereafter
    the model is refit every ``refit_every`` bars on *all* data seen so far.
    Between refits the filtered state probability is carried forward online, so
    the probability at ``t`` never uses an observation after ``t``.

    ``n_init`` random restarts guard against a poor EM optimum; ``seed`` fixes
    them so a run is reproducible.

    ``min_separation`` and ``min_persistence`` define what counts as a *usable*
    fit, in standardised ΔX units.  EM on a low signal-to-noise series will
    sometimes converge to two states that are statistically indistinguishable, or
    to a "regime" the process leaves on the next bar — neither is a regime in the
    sense the thesis means, and because each refit warm-starts from the last one,
    a single such fit propagates to the end of the sample.  A fit that fails
    either check triggers a cold restart with ``degenerate_restart_factor`` times
    the usual number of initialisations, and the occurrence is counted in
    :attr:`RegimePath.degenerate_refits` rather than being swallowed.
    """

    n_states: int = 2
    min_train: int = 756
    refit_every: int = 63
    n_init: int = 5
    max_iter: int = 200
    tol: float = 1e-6
    seed: int = 20240101
    min_separation: float = 0.05
    min_persistence: float = 0.5
    degenerate_restart_factor: int = 4

    def __post_init__(self) -> None:
        if self.n_states < 2:
            raise ValueError("n_states must be >= 2")
        if self.min_train <= self.n_states * 10:
            raise ValueError("min_train is too small to fit the HMM")
        if self.refit_every < 1:
            raise ValueError("refit_every must be >= 1")
        if self.min_separation < 0.0:
            raise ValueError("min_separation must be non-negative")
        if not 0.0 <= self.min_persistence < 1.0:
            raise ValueError("min_persistence must be in [0, 1)")
        if self.degenerate_restart_factor < 1:
            raise ValueError("degenerate_restart_factor must be >= 1")


@dataclass(slots=True, frozen=True)
class SignalConfig:
    """
    Trend / reversion blend.

        s_t = clip(w_trend * (2 p_broad_t - 1) - w_revert * gate_t * tanh(z_t / k), -1, 1)

    where ``gate_t = 1`` iff ``|z_t| >= gate_threshold``.  The gate is explicit
    on purpose: without it the reversion term leaks into every bar and the two
    claims under test (persistent trend, reversion at extremes) can no longer be
    attributed separately.

    Set ``w_revert = 0`` to test the trend claim alone.
    """

    w_trend: float = 1.0
    w_revert: float = 0.5
    gate_threshold: float = 1.5
    tanh_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.w_trend < 0.0 or self.w_revert < 0.0:
            raise ValueError("signal weights must be non-negative")
        if self.gate_threshold < 0.0:
            raise ValueError("gate_threshold must be non-negative")
        if self.tanh_scale <= 0.0:
            raise ValueError("tanh_scale must be strictly positive")


@dataclass(slots=True, frozen=True)
class SizingConfig:
    """
    Volatility targeting and fractional Kelly on the *spread*.

    The spread runs at 4–6% annualised vol, so an unscaled position produces a
    P&L indistinguishable from noise.  Sizing is therefore

        w_t = clip(s_t * vol_target_t / sigma_spread_t, ±max_leverage)

    with ``sigma_spread_t`` a causal EWMA of the realised spread vol and

        vol_target_t = clip(kelly_fraction * SR_oos_t, 0, max_vol_target).

    Kelly for a continuous bet sets the optimal *portfolio volatility* equal to
    the Sharpe ratio, so a quarter-Kelly sleeve targets ``0.25 * SR``.  ``SR_oos_t``
    is the Sharpe of the strategy's own realised (unlevered) returns up to
    ``t-1`` only — never an in-sample or full-sample estimate.  Before
    ``kelly_warmup`` bars of realised returns exist, ``prior_sharpe`` stands in.

    ``rebalance_band`` is an absolute no-trade zone on gross exposure: the held
    weight only moves when the target has drifted at least that far, which stops
    the book churning on ``s_t`` noise.
    """

    max_vol_target: float = 0.10
    kelly_fraction: float = 0.25
    prior_sharpe: float = 0.40
    kelly_warmup: int = 252
    vol_halflife: int = 63
    vol_min_periods: int = 63
    vol_floor: float = 0.01
    max_leverage: float = 2.0
    rebalance_band: float = 0.10

    def __post_init__(self) -> None:
        if not 0.0 < self.kelly_fraction <= 1.0:
            raise ValueError("kelly_fraction must be in (0, 1]")
        if self.max_vol_target <= 0.0:
            raise ValueError("max_vol_target must be strictly positive")
        if self.vol_floor <= 0.0:
            raise ValueError("vol_floor must be strictly positive")
        if self.max_leverage <= 0.0:
            raise ValueError("max_leverage must be strictly positive")
        if self.rebalance_band < 0.0:
            raise ValueError("rebalance_band must be non-negative")


@dataclass(slots=True, frozen=True)
class ValidationConfig:
    """
    Walk-forward, labelling and deflation settings.

    ``embargo`` must be at least the effective memory of the filters — both the
    Kalman residual scale and the HMM carry state across the train/test boundary,
    so a naive split leaks.  :func:`effective_memory_bars` derives a floor from
    the other configs and :class:`BreadthConfig` validates against it.

    ``purge`` removes training observations whose forward label window overlaps
    the test window (López de Prado, 2018, §7.4); with a ``horizon``-bar triple
    barrier the natural value is ``horizon``.
    """

    train_size: int = 1260
    test_size: int = 252
    step: int = 252
    embargo: int = 315
    purge: int = 21
    expanding: bool = True
    barrier_horizon: int = 21
    barrier_upper: float = 1.0
    barrier_lower: float = 1.0
    n_random_benchmarks: int = 200
    benchmark_seed: int = 7

    def __post_init__(self) -> None:
        for name in ("train_size", "test_size", "step"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.embargo < 0 or self.purge < 0:
            raise ValueError("embargo and purge must be non-negative")
        if self.barrier_horizon < 1:
            raise ValueError("barrier_horizon must be >= 1")


def effective_memory_bars(kalman: KalmanConfig, regime: RegimeConfig) -> int:
    """
    Lower bound on the embargo, in bars, implied by the filters' memory.

    An EWMA with half-life ``h`` retains ~3% of its weight after ``5h`` bars;
    the HMM's filtered probability is carried across an entire refit interval.
    Take the larger of the two, so no test observation is separated from the
    training data by less than the horizon over which the filters still
    remember it.
    """
    return max(5 * kalman.sigma_halflife, regime.refit_every)


@dataclass(slots=True, frozen=True)
class BreadthConfig:
    """Full description of one breadth-rotation run."""

    universe: UniverseSpec = US_PAIR
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    sizing: SizingConfig = field(default_factory=SizingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    def __post_init__(self) -> None:
        floor = effective_memory_bars(self.kalman, self.regime)
        if self.validation.embargo < floor:
            raise ValueError(
                f"embargo ({self.validation.embargo}) is shorter than the filters' "
                f"effective memory ({floor} bars); the walk-forward would leak."
            )

    def describe(self) -> dict[str, float | int | str]:
        """Flat parameter map — the key a trial ledger hashes to count trials."""
        out: dict[str, float | int | str] = {"universe": self.universe.name}
        for section in ("kalman", "regime", "signal", "sizing", "validation"):
            block = getattr(self, section)
            for spec in fields(block):
                out[f"{section}.{spec.name}"] = getattr(block, spec.name)
        return out


@dataclass(slots=True, frozen=True)
class PairPrices:
    """
    Aligned adjusted closes for one universe.

    Attributes
    ----------
    dates       ``datetime64[ns]`` UTC timestamps, strictly increasing.
    breadth     Adjusted close of the equal-weight leg.
    benchmark   Adjusted close of the cap-weight leg.
    universe    The pair these prices belong to.
    as_of       When the data was pulled from the vendor.  Two runs of the same
                window can differ if the vendor restated adjustments, so the
                as-of stamp travels with the cache and into the report.
    """

    dates: NDArray[np.datetime64]
    breadth: NDArray[np.float64]
    benchmark: NDArray[np.float64]
    universe: UniverseSpec
    as_of: datetime

    def __post_init__(self) -> None:
        n = self.dates.shape[0]
        if self.breadth.shape != (n,) or self.benchmark.shape != (n,):
            raise ValueError("dates, breadth and benchmark must be the same length")

    def __len__(self) -> int:
        return int(self.dates.shape[0])

    def log_ratio(self) -> NDArray[np.float64]:
        """``X_t = log(breadth_t / benchmark_t)`` — the only series modelled."""
        return np.log(self.breadth / self.benchmark)
