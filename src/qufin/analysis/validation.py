"""
Backtest validation primitives: purged CV, triple-barrier labels, deflated Sharpe.

These are strategy-agnostic and deliberately sit outside any one study.  They
exist to make a backtest harder to believe, not easier:

* :func:`purged_walk_forward_splits` — walk-forward folds with a purge *and* an
  embargo.  A plain split leaks whenever the features carry memory across the
  boundary or the labels look forward past it; both are true of any filtered
  signal with a forward-return target.
* :func:`triple_barrier_labels` — López de Prado's first-touch labelling, so
  signal quality can be scored independently of the sizing rule.  A signal that
  only looks good once a vol-targeted Kelly overlay is bolted on is a sizing
  result, not a signal result.
* :func:`deflated_sharpe_ratio` — the Sharpe you are entitled to claim after
  accounting for how many configurations you tried, and for the non-normality of
  the return stream.  :class:`TrialLedger` counts the trials programmatically so
  the number in the report is not a guess made after the fact.

References
----------
Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*.
López de Prado (2018), *Advances in Financial Machine Learning*, ch. 3, 7, 8.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from ..data._types import to_numpy_1d
from ._kernels import triple_barrier_kernel

__all__ = [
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

_ANNUAL = 252.0
_EULER = 0.5772156649015329


@dataclass(slots=True, frozen=True)
class Fold:
    """
    One purged, embargoed walk-forward fold.

    Attributes
    ----------
    fold_id      Zero-based index.
    train        Indices usable for fitting, after purging.
    test         Indices scored out of sample.
    purged       Training indices removed because their label window overlapped
                 the test window.
    embargoed    Indices between the end of training and the start of testing,
                 dropped so the filters' memory has decayed before scoring.
    """

    fold_id: int
    train: NDArray[np.int64]
    test: NDArray[np.int64]
    purged: NDArray[np.int64]
    embargoed: NDArray[np.int64]

    def __post_init__(self) -> None:
        if self.train.size and self.test.size:
            if int(self.train.max()) >= int(self.test.min()):
                raise ValueError("train indices must all precede the test window")


def purged_walk_forward_splits(
    n: int,
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    embargo: int = 0,
    purge: int = 0,
    expanding: bool = True,
) -> Iterator[Fold]:
    """
    Generate sequential train/test folds separated by a purge and an embargo.

    The separation between the last usable training index and the first test
    index is ``purge + embargo`` bars.  The two serve different purposes and are
    carved from different places, so a report can say which one it relied on:

    *Purge* is taken out of the **training window's tail**: those observations'
    labels extend into the test period, so with an ``h``-bar forward return the
    last ``h`` training rows already know part of the test outcome.  It shortens
    the usable training set to ``train_size - purge`` without moving the test
    window.

    *Embargo* is a **dead zone between the windows** that belongs to neither.
    Any filter with memory — a Kalman residual scale, an HMM alpha, an EWMA vol —
    carries training information forward, so the embargo must be at least the
    filters' effective memory, not a token few bars.

    Parameters
    ----------
    n           Number of observations.
    train_size  Initial (``expanding=True``) or fixed (``False``) train window,
                *before* purging; the usable training set is ``train_size - purge``.
    test_size   Bars per test window.
    step        Bars between fold starts; defaults to ``test_size`` for
                non-overlapping test windows.
    embargo     Feature-memory gap between the windows.
    purge       Label-horizon bars dropped from the training tail.
    expanding   Grow the training window each fold instead of sliding it.

    Yields
    ------
    Fold

    Raises
    ------
    ValueError
        If a single fold cannot fit in ``n`` observations.
    """
    if train_size < 1 or test_size < 1:
        raise ValueError("train_size and test_size must be >= 1")
    if embargo < 0 or purge < 0:
        raise ValueError("embargo and purge must be non-negative")
    stride = step if step is not None else test_size
    if stride < 1:
        raise ValueError("step must be >= 1")

    if purge >= train_size:
        raise ValueError(f"purge ({purge}) would consume the whole training window ({train_size})")
    if train_size + embargo + test_size > n:
        raise ValueError(
            f"train_size + embargo + test_size ({train_size + embargo + test_size}) exceeds n ({n})"
        )

    idx = np.arange(n, dtype=np.int64)
    fold_id = 0
    train_start = 0
    cur_train = train_size
    while True:
        train_end = train_start + cur_train
        test_start = train_end + embargo
        test_end = test_start + test_size
        if test_end > n:
            return

        purge_start = train_end - purge
        yield Fold(
            fold_id=fold_id,
            train=idx[train_start:purge_start],
            test=idx[test_start:test_end],
            purged=idx[purge_start:train_end],
            embargoed=idx[train_end:test_start],
        )

        fold_id += 1
        if expanding:
            cur_train += stride
        else:
            train_start += stride


@dataclass(slots=True, frozen=True)
class TripleBarrierResult:
    """
    First-touch labels on forward returns.

    Attributes
    ----------
    label      ``+1`` upper barrier touched first, ``-1`` lower, ``0`` the
               vertical (time) barrier expired.
    touch      Bars until the touch; ``-1`` where no forward window exists.
    realised   Log return at the touch.
    upper      Upper barrier in log-return units, per observation.
    lower      Lower barrier (a positive magnitude).
    horizon    Vertical barrier, in bars.
    """

    label: NDArray[np.int64]
    touch: NDArray[np.int64]
    realised: NDArray[np.float64]
    upper: NDArray[np.float64]
    lower: NDArray[np.float64]
    horizon: int

    @property
    def usable(self) -> NDArray[np.bool_]:
        """Observations with a real forward window."""
        return self.touch > 0

    def hit_rate(self, signal: NDArray[np.float64]) -> float:
        """
        Fraction of directional calls the labels agree with.

        Only bars where the signal takes a side *and* a horizontal barrier was
        touched count — scoring a vertical-barrier expiry as a miss would
        penalise the signal for the market doing nothing.
        """
        mask = self.usable & (self.label != 0) & (np.sign(signal) != 0)
        if not np.any(mask):
            return float("nan")
        agree = np.sign(signal[mask]) == self.label[mask]
        return float(np.mean(agree))


def triple_barrier_labels(
    log_prices: Any,
    volatility: Any,
    *,
    horizon: int = 21,
    upper_mult: float = 1.0,
    lower_mult: float = 1.0,
) -> TripleBarrierResult:
    """
    Label forward moves against volatility-scaled barriers.

    Parameters
    ----------
    log_prices  Cumulative log price (or log spread) series, shape ``(T,)``.
    volatility  Per-bar volatility estimate in the same units, shape ``(T,)``.
                Must be causal — it sets the barrier at ``t`` and a full-sample
                estimate would size the barriers using the very moves being
                labelled.
    horizon     Vertical barrier, in bars.
    upper_mult  Upper barrier at ``upper_mult * volatility * sqrt(horizon)``.
    lower_mult  Lower barrier magnitude, same scaling.  Asymmetric barriers are
                allowed and are the honest choice for a series with drift.

    Returns
    -------
    TripleBarrierResult
    """
    p = to_numpy_1d(log_prices)
    v = to_numpy_1d(volatility)
    if p.shape != v.shape:
        raise ValueError(f"log_prices {p.shape} and volatility {v.shape} must match")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if upper_mult <= 0.0 or lower_mult <= 0.0:
        raise ValueError("barrier multipliers must be strictly positive")

    scale = v * math.sqrt(horizon)
    upper = upper_mult * scale
    lower = lower_mult * scale
    label, touch, realised = triple_barrier_kernel(
        np.ascontiguousarray(p),
        np.ascontiguousarray(upper),
        np.ascontiguousarray(lower),
        horizon,
    )
    return TripleBarrierResult(
        label=label,
        touch=touch,
        realised=realised,
        upper=upper,
        lower=lower,
        horizon=horizon,
    )


@dataclass(slots=True)
class TrialLedger:
    """
    Programmatic count of every configuration evaluated.

    The deflated Sharpe ratio is only as honest as the trial count fed into it,
    and a number recalled at writing-up time is always too low — it omits the
    configurations that were tried and abandoned, which are exactly the ones
    that inflate the selection bias.  Register every evaluation here as it
    happens and the count is a record rather than a recollection.

    Duplicate configurations are counted once (re-running an identical config
    is not a new trial); the ledger keys on the sorted parameter map.
    """

    trials: dict[str, float] = field(default_factory=lambda: {})
    labels: dict[str, str] = field(default_factory=lambda: {})

    @staticmethod
    def _key(params: Mapping[str, Any]) -> str:
        return json.dumps({k: str(v) for k, v in sorted(params.items())}, sort_keys=True)

    def record(self, params: Mapping[str, Any], sharpe: float, *, label: str = "") -> str:
        """Register one evaluated configuration and its realised Sharpe."""
        key = self._key(params)
        self.trials[key] = float(sharpe)
        if label:
            self.labels[key] = label
        return key

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    def sharpes(self) -> NDArray[np.float64]:
        return np.array(list(self.trials.values()), dtype=np.float64)

    def variance(self) -> float:
        """
        Cross-trial variance of the Sharpe ratios.

        This is the dispersion term in the deflated Sharpe: a wide spread across
        configurations means the best one was more likely to be luck.  Falls back
        to NaN below two trials, where the concept is undefined.
        """
        s = self.sharpes()
        return float(np.var(s, ddof=1)) if s.size >= 2 else float("nan")

    def summary(self) -> str:
        s = self.sharpes()
        if s.size == 0:
            return "TrialLedger: no trials recorded"
        return (
            f"TrialLedger: {s.size} trial(s), "
            f"best SR={s.max():.3f}, median={float(np.median(s)):.3f}, "
            f"var={self.variance():.4f}"
        )


def probabilistic_sharpe_ratio(
    sharpe: float,
    *,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark: float = 0.0,
) -> float:
    """
    P(true Sharpe > ``benchmark``) given the estimate's non-normal sampling error.

    ``sharpe`` and ``benchmark`` must be in the same (typically annualised)
    units as each other, but the standard error uses the per-observation count,
    so pass the *non-annualised* Sharpe and benchmark for a correct answer.
    :func:`deflated_sharpe_ratio` handles the conversion for you.
    """
    if n_obs < 2:
        return float("nan")
    denom = 1.0 - skew * sharpe + 0.25 * (kurtosis - 1.0) * sharpe * sharpe
    if denom <= 0.0:
        return float("nan")
    stat = (sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(norm.cdf(stat))


def expected_max_sharpe(n_trials: int, trial_variance: float) -> float:
    """
    Expected maximum Sharpe from ``n_trials`` draws of a zero-skill strategy.

    The Bailey–López de Prado approximation to the expected maximum of ``N``
    independent normals with variance ``trial_variance``.  This is the bar a
    reported Sharpe has to clear before it means anything: run enough
    configurations and one of them *will* look good.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if not math.isfinite(trial_variance) or trial_variance <= 0.0:
        return 0.0
    if n_trials == 1:
        return 0.0
    sd = math.sqrt(trial_variance)
    n = float(n_trials)
    upper = float(norm.ppf(1.0 - 1.0 / n))
    tail = float(norm.ppf(1.0 - 1.0 / (n * math.e)))
    return sd * ((1.0 - _EULER) * upper + _EULER * tail)


def deflated_sharpe_ratio(
    returns: Any,
    *,
    n_trials: int,
    trial_variance: float,
    periods_per_year: float = _ANNUAL,
) -> dict[str, float]:
    """
    Deflated Sharpe ratio of a realised return stream.

    Deflation replaces the null "true Sharpe is zero" with "true Sharpe is the
    best you would expect from ``n_trials`` coin flips", and prices in the
    return stream's skew and fat tails, which make a high Sharpe easier to
    achieve by luck than a normal approximation suggests.

    Parameters
    ----------
    returns          Realised per-period returns.
    n_trials         Number of configurations tried — take it from a
                     :class:`TrialLedger`, not from memory.
    trial_variance   Cross-trial variance of the candidate Sharpes.
    periods_per_year Annualisation factor for the reported figures.

    Returns
    -------
    dict
        ``sharpe`` (annualised), ``sharpe_per_period``, ``benchmark`` (the
        expected-max threshold, annualised), ``dsr`` (the deflated probability),
        ``psr`` (the undeflated probability), ``skew``, ``kurtosis``, ``n_obs``.

    Notes
    -----
    A ``dsr`` below 0.5 means the strategy has not cleared the bar set by its
    own search: the observed Sharpe is *less* than what the search would be
    expected to turn up from noise.  That is a falsification, and it is the
    result this harness is built to be able to return.
    """
    r = to_numpy_1d(returns)
    r = r[np.isfinite(r)]
    n = r.shape[0]
    if n < 3:
        raise ValueError("need at least 3 finite returns")

    mean = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 0.0:
        raise ValueError("return stream has zero variance")

    sr = mean / sd
    centred = (r - mean) / sd
    skew = float(np.mean(centred**3))
    kurt = float(np.mean(centred**4))

    threshold = expected_max_sharpe(n_trials, trial_variance)
    dsr = probabilistic_sharpe_ratio(sr, n_obs=n, skew=skew, kurtosis=kurt, benchmark=threshold)
    psr = probabilistic_sharpe_ratio(sr, n_obs=n, skew=skew, kurtosis=kurt, benchmark=0.0)

    ann = math.sqrt(periods_per_year)
    return {
        "sharpe": sr * ann,
        "sharpe_per_period": sr,
        "benchmark": threshold * ann,
        "benchmark_per_period": threshold,
        "dsr": dsr,
        "psr": psr,
        "skew": skew,
        "kurtosis": kurt,
        "n_obs": float(n),
        "n_trials": float(n_trials),
    }


def matched_turnover_random_signals(
    signal: Any,
    *,
    n_paths: int,
    seed: int = 0,
) -> NDArray[np.float64]:
    """
    Random-sign signals with the same magnitude path and turnover as ``signal``.

    Beating zero is not the bar.  A signal that trades a volatility-targeted
    spread will show *some* return simply from the sizing rule's exposure to a
    drifting series, so the null has to hold magnitude and trading frequency
    fixed and randomise only the *direction*.

    The construction preserves ``|signal_t|`` exactly and performs the same
    *number* of direction changes as the original, but places them at uniformly
    random bars.  Keeping the original flip *dates* would be a much weaker null:
    the sign path is then determined up to a single global sign, so however many
    paths are requested there are only two distinct surrogates, and the resulting
    "distribution" is two points.  Randomising the flip times keeps turnover
    matched — the cost bill is the same — while giving the null the variety it
    needs to be informative.

    Returns
    -------
    ``(n_paths, T)`` array of surrogate signals.
    """
    s = to_numpy_1d(signal)
    n = s.shape[0]
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")

    sign = np.sign(s)
    # Forward-fill the last non-zero sign so a pass through zero is not counted
    # as a direction change; a flip is a bar whose sign differs from the last
    # one that had an opinion.
    nonzero = sign != 0.0
    idx = np.where(nonzero, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    held_sign = sign[idx]
    previous = np.concatenate([[0.0], held_sign[:-1]])
    n_flips = int(np.sum(nonzero & (previous != 0.0) & (sign != previous)))

    rng = np.random.default_rng(seed)
    magnitude = np.abs(s)
    out = np.empty((n_paths, n))
    positions: NDArray[np.int64] = np.arange(1, max(n, 1), dtype=np.int64)
    n_positions = int(positions.shape[0])
    for p in range(n_paths):
        marks = np.zeros(n, dtype=np.int64)
        if n_flips > 0 and n_positions > 0:
            chosen = rng.choice(positions, size=min(n_flips, n_positions), replace=False)
            marks[chosen] = 1
        parity = np.where(np.cumsum(marks) % 2 == 0, 1.0, -1.0)
        start = 1.0 if rng.random() < 0.5 else -1.0
        out[p] = start * parity * magnitude
    return out
