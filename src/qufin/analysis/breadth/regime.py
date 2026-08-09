"""
Two-state Gaussian HMM on the daily change in the breadth log ratio.

State 1 is *broadening* (positive mean ``ΔX``), state 0 is *narrowing*.  The
model is refit on an expanding window every ``refit_every`` bars; between
refits the filtered state probability is carried forward online.

Two failure modes are handled explicitly, because both are silent:

**Look-ahead.**  A single Baum-Welch fit on the full sample and a Viterbi decode
of the whole path is the obvious implementation and it is useless for
backtesting: the transition matrix, the state means and the smoothed posterior
at ``t`` all condition on the entire history including the future.  Here the
model in force at ``t`` was fit strictly before ``t``, and the probability is a
forward-only ``alpha`` recursion (:func:`_kernels.forward_filter_kernel`).

**Label switching.**  EM has no notion of which state is "state 0"; the labels
it returns are an artefact of the random initialisation.  Refit quarterly and
the raw labels permute at arbitrary dates, so a signal built on ``p[:, 0]``
flips sign for reasons that have nothing to do with the market.  Every fit is
therefore canonicalised by sorting states on the mean of ``ΔX``, and the carried
alpha vector is permuted the same way so the online recursion stays coherent
across the boundary.

Scaling
-------
``ΔX`` is standardised by the *first training window's* standard deviation before
any fitting, and the fitted parameters are kept in those units throughout.  This
is not cosmetic.  Daily ``ΔX`` has a variance around 7e-6, while the covariance
ridges inside :mod:`qufin.markov.ghmm` (1e-3 at initialisation, 1e-4 in the
M-step) are sized for data of order 1 — applied to raw ``ΔX`` they exceed the
true variance by more than an order of magnitude, the emission densities become
indistinguishable, and EM converges to two identical states with a memoryless
transition matrix.  The scale is taken once, from data that precedes every bar
the model is applied to, so standardisation introduces no look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ...markov.ghmm import GaussianHMMFit
from ._kernels import forward_filter_kernel, univariate_baum_welch_kernel
from ._types import RegimeConfig

__all__ = [
    "RegimeFit",
    "RegimePath",
    "canonicalise",
    "filtered_regime_path",
    "is_degenerate",
    "refit_from",
]

_EPS = 1e-12
_VAR_FLOOR = 1e-12


@dataclass(slots=True, frozen=True)
class RegimeFit:
    """One expanding-window fit and the range of bars it governs."""

    fit_at: int
    train_end: int
    applies_from: int
    applies_to: int
    model: GaussianHMMFit
    state_means: NDArray[np.float64]
    persistence: NDArray[np.float64]

    @property
    def separation(self) -> float:
        """Gap between the highest- and lowest-mean state, in ΔX units."""
        return float(self.state_means[-1] - self.state_means[0])

    @property
    def expected_duration(self) -> NDArray[np.float64]:
        """Expected bars spent in each state, ``1 / (1 - a_kk)``."""
        return 1.0 / np.maximum(1.0 - self.persistence, _EPS)


@dataclass(slots=True, frozen=True)
class RegimePath:
    """
    Online regime probabilities aligned to the *price* index.

    Attributes
    ----------
    p_broad     ``P(broadening at t | ΔX up to t)``, shape ``(T,)`` where ``T``
                is the number of prices.  NaN before the first fit is available.
    p_states    Full ``(T, K)`` filtered posterior, same alignment.
    fits        The models used, in order.
    n_refits    ``len(fits)``.
    label_flips Number of refits at which the raw EM labelling disagreed with
                the canonical ordering — i.e. how often label switching would
                have flipped the signal had it not been handled.
    degenerate_refits
                Number of refits whose first attempt failed
                :func:`is_degenerate` and had to be re-fit from scratch.  A
                large count means the series does not support a two-regime
                description and the trend claim is resting on nothing.
    """

    p_broad: NDArray[np.float64]
    p_states: NDArray[np.float64]
    fits: tuple[RegimeFit, ...]
    n_refits: int
    label_flips: int
    degenerate_refits: int

    def __len__(self) -> int:
        return int(self.p_broad.shape[0])


def canonicalise(model: GaussianHMMFit) -> tuple[GaussianHMMFit, bool]:
    """
    Reorder a fitted HMM's states by ascending mean of the first feature.

    Returns the reordered model and whether any reordering was needed.  With
    the states sorted, index ``K-1`` is always the highest-mean (broadening)
    state regardless of what EM happened to call it.
    """
    order = np.argsort(model.means[:, 0], kind="stable")
    changed = bool(np.any(order != np.arange(model.n_states)))
    if not changed:
        return model, False

    perm = np.asarray(order, dtype=np.intp)
    return (
        GaussianHMMFit(
            transition_matrix=model.transition_matrix[np.ix_(perm, perm)],
            means=model.means[perm],
            covars=model.covars[perm],
            initial_probs=model.initial_probs[perm],
            n_states=model.n_states,
            n_features=model.n_features,
            log_likelihood=model.log_likelihood,
            n_iter=model.n_iter,
            converged=model.converged,
        ),
        True,
    )


def _log_emissions(obs: NDArray[np.float64], model: GaussianHMMFit) -> NDArray[np.float64]:
    """``(T, K)`` log N(x_t | mu_k, sigma_k) for a univariate emission."""
    means = model.means[:, 0]
    variances = np.maximum(model.covars[:, 0, 0], _VAR_FLOOR)
    diff = obs[:, None] - means[None, :]
    return -0.5 * (np.log(2.0 * np.pi * variances)[None, :] + diff * diff / variances[None, :])


def refit_from(
    obs: NDArray[np.float64],
    previous: GaussianHMMFit,
    *,
    max_iter: int,
    tol: float,
) -> GaussianHMMFit:
    """
    Warm-started Baum-Welch: continue EM for ``obs`` from ``previous``.

    Every quarterly refit re-estimates on an expanding window that differs from
    the last one by a few percent of its length, so restarting EM from scratch
    with random initialisations is both wasteful and actively harmful — it
    re-randomises the labelling and can land in a different local optimum on
    essentially the same data, producing a discontinuity in the signal that is
    an artefact of the optimiser rather than of the market.  Seeding from the
    previous (canonicalised) fit keeps consecutive models comparable, and the
    canonicalisation still runs afterwards to catch the cases where the states
    genuinely swap order.

    The EM loop itself runs in
    :func:`~._kernels.univariate_baum_welch_kernel`; ``tol`` is a *relative*
    log-likelihood tolerance there, because the absolute log-likelihood grows
    with the expanding window and a fixed epsilon would tighten every refit.
    """
    if obs.ndim != 1:
        raise ValueError("warm-start refit expects a 1-D observation series")
    if previous.n_features != 1:
        raise ValueError("warm-start refit only supports univariate emissions")

    mu, var, trans, pi, ll, n_iter, converged = univariate_baum_welch_kernel(
        np.ascontiguousarray(obs),
        np.ascontiguousarray(previous.means[:, 0]),
        np.ascontiguousarray(previous.covars[:, 0, 0]),
        np.ascontiguousarray(previous.transition_matrix),
        np.ascontiguousarray(previous.initial_probs),
        max_iter,
        tol,
        _VAR_FLOOR,
    )
    return GaussianHMMFit(
        transition_matrix=trans,
        means=mu[:, None],
        covars=var.reshape(previous.n_states, 1, 1),
        initial_probs=pi,
        n_states=previous.n_states,
        n_features=1,
        log_likelihood=float(ll),
        n_iter=int(n_iter),
        converged=bool(converged),
    )


def _separation(model: GaussianHMMFit) -> float:
    """Gap between the extreme state means, in units of their pooled spread."""
    means = np.sort(model.means[:, 0])
    pooled = float(np.sqrt(np.mean(model.covars[:, 0, 0])))
    return float(means[-1] - means[0]) / pooled if pooled > 0.0 else 0.0


def is_degenerate(model: GaussianHMMFit, config: RegimeConfig) -> bool:
    """
    True when a fit does not describe regimes in the sense the thesis means.

    Two ways to fail.  The states may be statistically indistinguishable —
    means separated by less than ``min_separation`` pooled standard deviations,
    so the "regime" label carries no information.  Or a state may have no
    persistence: a transition matrix with ``a_kk`` below ``min_persistence``
    describes a process that leaves the state almost immediately, which is a
    high-frequency oscillation rather than a regime, and produces a signal that
    flips constantly.
    """
    if _separation(model) < config.min_separation:
        return True
    return bool(np.any(np.diag(model.transition_matrix) < config.min_persistence))


def _random_start(
    obs: NDArray[np.float64], n_states: int, rng: np.random.Generator
) -> GaussianHMMFit:
    """
    Random initialisation for a cold EM restart, on standardised observations.

    Means are drawn from randomly-spread quantiles of the data rather than from
    random rows: a two-state fit seeded from two nearby observations starts
    almost symmetric, and EM has no gradient to break the tie.  The transition
    matrix starts strongly diagonal because the hypothesis under test is that
    regimes *persist* — starting from a memoryless matrix biases the search
    towards the degenerate solution the guard then has to reject.
    """
    quantiles = np.sort(rng.uniform(0.05, 0.95, size=n_states))
    means = np.quantile(obs, quantiles).reshape(n_states, 1)
    variance = max(float(np.var(obs)), _VAR_FLOOR)
    covars = np.full((n_states, 1, 1), variance)
    stay = rng.uniform(0.90, 0.99)
    trans = np.full((n_states, n_states), (1.0 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(trans, stay)
    return GaussianHMMFit(
        transition_matrix=trans,
        means=means,
        covars=covars,
        initial_probs=np.full(n_states, 1.0 / n_states),
        n_states=n_states,
        n_features=1,
        log_likelihood=-np.inf,
        n_iter=0,
        converged=False,
    )


def _cold_fit(
    obs: NDArray[np.float64],
    config: RegimeConfig,
    rng: np.random.Generator,
    n_init: int,
) -> GaussianHMMFit:
    """
    Multi-restart EM from random initialisations, keeping the best usable optimum.

    Restarts run through the same numba kernel as the warm-started refits rather
    than through :func:`qufin.markov.ghmm.fit`.  Two reasons: the generic fitter's
    covariance ridges are sized for O(1) data and destroy a series with variance
    1e-5 (see the module docstring), and its forward/backward recursions run in
    Python, which makes the restart budget the dominant cost of the whole study.

    A restart that converges to a degenerate optimum is kept only if nothing
    better was found — the caller still sees the degeneracy and counts it.
    """
    best: GaussianHMMFit | None = None
    best_usable: GaussianHMMFit | None = None
    for _ in range(max(n_init, 1)):
        candidate = refit_from(
            obs,
            _random_start(obs, config.n_states, rng),
            max_iter=config.max_iter,
            tol=config.tol,
        )
        if best is None or candidate.log_likelihood > best.log_likelihood:
            best = candidate
        if not is_degenerate(candidate, config) and (
            best_usable is None or candidate.log_likelihood > best_usable.log_likelihood
        ):
            best_usable = candidate

    assert best is not None
    return best_usable if best_usable is not None else best


def filtered_regime_path(x: NDArray[np.float64], config: RegimeConfig) -> RegimePath:
    """
    Fit and filter the regime model over the breadth log ratio.

    Parameters
    ----------
    x       Log-ratio series ``X``, shape ``(T,)``.  Differenced internally.
    config  Refit cadence, state count and EM settings.

    Returns
    -------
    RegimePath
        ``p_broad`` is aligned to ``x``: entry ``t`` is the probability implied
        by observations of ``ΔX`` through ``t`` (i.e. through price ``x[t]``).
        Entries before ``config.min_train + 1`` are NaN — there is no model yet
        and the signal layer must treat them as "no opinion", not as 0.5.

    Raises
    ------
    ValueError
        If the series is shorter than ``min_train + 2``.
    """
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if arr.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {arr.shape}")
    n_prices = arr.shape[0]
    if n_prices < config.min_train + 2:
        raise ValueError(
            f"need at least min_train + 2 = {config.min_train + 2} prices, got {n_prices}"
        )

    dx_raw = np.diff(arr)  # dx[i] is the move from price i to price i+1
    n = dx_raw.shape[0]

    # See the module docstring: EM is fit in standardised units, using a scale
    # taken from the first training window only.
    scale = float(np.std(dx_raw[: config.min_train]))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("the first training window of ΔX has zero or non-finite scale")
    dx = dx_raw / scale

    # Refit boundaries, expressed as the number of ΔX observations used to fit.
    # The model fit on dx[:r] first applies at dx index r — the first observation
    # it has not seen.
    boundaries = list(range(config.min_train, n, config.refit_every))
    if not boundaries:
        boundaries = [config.min_train]

    rng = np.random.default_rng(config.seed)
    fits: list[RegimeFit] = []
    log_emit_stack: list[NDArray[np.float64]] = []
    log_trans_stack: list[NDArray[np.float64]] = []
    label_flips = 0

    previous: GaussianHMMFit | None = None
    degenerate = 0
    for idx, train_end in enumerate(boundaries):
        window = dx[:train_end]
        if previous is None:
            raw = _cold_fit(window, config, rng, config.n_init)
        else:
            raw = refit_from(window, previous, max_iter=config.max_iter, tol=config.tol)

        if is_degenerate(raw, config):
            # A degenerate fit would be inherited by every later warm start, so
            # pay for a wider search rather than carrying it forward.
            degenerate += 1
            retry = _cold_fit(window, config, rng, config.n_init * config.degenerate_restart_factor)
            if not is_degenerate(retry, config) or _separation(retry) > _separation(raw):
                raw = retry

        model, flipped = canonicalise(raw)
        previous = model
        label_flips += int(flipped)

        applies_from = train_end
        applies_to = boundaries[idx + 1] if idx + 1 < len(boundaries) else n
        fits.append(
            RegimeFit(
                fit_at=train_end,
                train_end=train_end,
                applies_from=applies_from,
                applies_to=applies_to,
                model=model,
                state_means=model.means[:, 0] * scale,
                persistence=np.diag(model.transition_matrix).copy(),
            )
        )
        log_emit_stack.append(_log_emissions(dx, model))
        log_trans_stack.append(np.log(np.maximum(model.transition_matrix, _EPS)))

    first = boundaries[0]
    model_index = np.zeros(n - first, dtype=np.int64)
    for idx, f in enumerate(fits):
        model_index[f.applies_from - first : f.applies_to - first] = idx

    log_emit = np.stack([e[first:] for e in log_emit_stack])
    log_trans = np.stack(log_trans_stack)
    # The online filter starts at the first governed observation from the
    # stationary-ish prior of the first model, not from a uniform guess.
    log_pi = np.log(np.maximum(fits[0].model.initial_probs, _EPS))

    filtered = forward_filter_kernel(
        np.ascontiguousarray(log_emit),
        np.ascontiguousarray(log_trans),
        np.ascontiguousarray(log_pi),
        model_index,
    )

    # dx index i corresponds to price index i + 1.
    p_states = np.full((n_prices, config.n_states), np.nan)
    p_states[first + 1 :] = filtered
    p_broad = p_states[:, -1].copy()

    return RegimePath(
        p_broad=p_broad,
        p_states=p_states,
        fits=tuple(fits),
        n_refits=len(fits),
        label_flips=label_flips,
        degenerate_refits=degenerate,
    )
