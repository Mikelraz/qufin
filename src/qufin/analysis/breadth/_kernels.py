"""
Numba kernels for the inherently-recursive parts of the breadth study.

Each loop here carries state from ``t-1`` to ``t`` and cannot be expressed as a
windowed polars/numpy expression: an EWMA that skips NaNs without resetting, an
HMM forward pass whose parameters change at refit boundaries, and a no-trade
band whose output at ``t`` depends on its own output at ``t-1``.  Everything
else in the package stays vectorised in the public modules.
"""

from __future__ import annotations

import numpy as np
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray


@njit(cache=True)  # type: ignore[misc]
def ewma_scale_kernel(
    x: NDArray[np.float64], decay: float, min_periods: int
) -> NDArray[np.float64]:
    """
    Causal EWMA standard deviation; ``out[t]`` depends on ``x[:t+1]`` only.

    Non-finite entries are skipped without resetting the running moments, and
    the bias-correcting weight sum is carried alongside the variance so an
    estimate is available before the weights have converged.
    """
    n = x.shape[0]
    out = np.full(n, np.nan)
    var = 0.0
    weight = 0.0
    for t in range(n):
        value = x[t]
        if np.isfinite(value):
            var = decay * var + (1.0 - decay) * value * value
            weight = decay * weight + (1.0 - decay)
        if weight > 0.0 and t + 1 >= min_periods:
            out[t] = np.sqrt(var / weight)
    return out


@njit(cache=True)  # type: ignore[misc]
def ewma_mean_kernel(x: NDArray[np.float64], decay: float, min_periods: int) -> NDArray[np.float64]:
    """Causal EWMA mean with the same NaN and warm-up semantics as above."""
    n = x.shape[0]
    out = np.full(n, np.nan)
    acc = 0.0
    weight = 0.0
    for t in range(n):
        value = x[t]
        if np.isfinite(value):
            acc = decay * acc + (1.0 - decay) * value
            weight = decay * weight + (1.0 - decay)
        if weight > 0.0 and t + 1 >= min_periods:
            out[t] = acc / weight
    return out


@njit(cache=True)  # type: ignore[misc]
def forward_filter_kernel(
    log_emit: NDArray[np.float64],
    log_trans: NDArray[np.float64],
    log_pi: NDArray[np.float64],
    model_index: NDArray[np.int64],
) -> NDArray[np.float64]:
    """
    Online (filtered) HMM state probabilities under time-varying parameters.

    ``model_index[t]`` selects which of the stacked ``log_trans`` / ``log_emit``
    parameter sets applies at ``t``, which is how a quarterly refit is applied
    without ever re-deriving an earlier probability from a later model.

    Parameters
    ----------
    log_emit     ``(M, T, K)`` log emission density of every observation under
                 every fitted model.
    log_trans    ``(M, K, K)`` log transition matrices.
    log_pi       ``(K,)`` log initial distribution for ``t = 0``.
    model_index  ``(T,)`` model in force at each step, non-decreasing.

    Returns
    -------
    ``(T, K)`` filtered probabilities ``P(state_t = k | obs_{0..t})``.

    Notes
    -----
    The alpha vector is renormalised every step (equivalently: the log alpha has
    its log-sum-exp subtracted), which both prevents underflow and makes the
    returned rows exact posteriors rather than joint densities.
    """
    n_obs, n_states = log_emit.shape[1], log_emit.shape[2]
    out = np.empty((n_obs, n_states))
    log_alpha = np.empty(n_states)
    scores = np.empty(n_states)

    m0 = model_index[0]
    for k in range(n_states):
        log_alpha[k] = log_pi[k] + log_emit[m0, 0, k]
    max_a = log_alpha.max()
    total = 0.0
    for k in range(n_states):
        total += np.exp(log_alpha[k] - max_a)
    norm = max_a + np.log(total)
    for k in range(n_states):
        log_alpha[k] -= norm
        out[0, k] = np.exp(log_alpha[k])

    for t in range(1, n_obs):
        m = model_index[t]
        for j in range(n_states):
            for i in range(n_states):
                scores[i] = log_alpha[i] + log_trans[m, i, j]
            max_s = scores.max()
            acc = 0.0
            for i in range(n_states):
                acc += np.exp(scores[i] - max_s)
            log_alpha[j] = max_s + np.log(acc) + log_emit[m, t, j]
        max_a = log_alpha.max()
        total = 0.0
        for k in range(n_states):
            total += np.exp(log_alpha[k] - max_a)
        norm = max_a + np.log(total)
        for k in range(n_states):
            log_alpha[k] -= norm
            out[t, k] = np.exp(log_alpha[k])
    return out


@njit(cache=True)  # type: ignore[misc]
def univariate_baum_welch_kernel(
    obs: NDArray[np.float64],
    means: NDArray[np.float64],
    variances: NDArray[np.float64],
    trans: NDArray[np.float64],
    pi: NDArray[np.float64],
    max_iter: int,
    rel_tol: float,
    var_floor: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    int,
    bool,
]:
    """
    Baum-Welch EM for a univariate Gaussian HMM, warm-started from the arguments.

    The generic implementation in :mod:`qufin.markov.ghmm` runs its forward and
    backward recursions in Python, which is fine for a single fit but not for an
    expanding-window study: a quarterly refit over two decades runs the
    recursion tens of millions of times.  Specialising to scalar emissions and
    compiling the whole EM loop turns that from minutes into well under a
    second, with no change to the estimator.

    Convergence uses a *relative* log-likelihood tolerance.  An absolute
    threshold is the wrong scale here because the log-likelihood grows with the
    expanding window, so a fixed epsilon silently becomes stricter every refit.

    Returns
    -------
    (means, variances, trans, pi, log_likelihood, n_iter, converged)
    """
    n = obs.shape[0]
    k = means.shape[0]

    mu = means.copy()
    var = variances.copy()
    a = trans.copy()
    p0 = pi.copy()

    alpha = np.empty((n, k))
    beta = np.empty((n, k))
    emit = np.empty((n, k))
    scale = np.empty(n)

    ll = 0.0
    prev_ll = -np.inf
    converged = False
    used = 0

    for it in range(1, max_iter + 1):
        used = it
        for j in range(k):
            inv = 1.0 / var[j]
            norm_const = 1.0 / np.sqrt(2.0 * np.pi * var[j])
            for t in range(n):
                d = obs[t] - mu[j]
                emit[t, j] = norm_const * np.exp(-0.5 * d * d * inv)

        # Scaled forward pass.
        total = 0.0
        for j in range(k):
            alpha[0, j] = p0[j] * emit[0, j]
            total += alpha[0, j]
        if total <= 0.0:
            total = 1e-300
        scale[0] = total
        for j in range(k):
            alpha[0, j] /= total
        ll = np.log(total)

        for t in range(1, n):
            total = 0.0
            for j in range(k):
                acc = 0.0
                for i in range(k):
                    acc += alpha[t - 1, i] * a[i, j]
                alpha[t, j] = acc * emit[t, j]
                total += alpha[t, j]
            if total <= 0.0:
                total = 1e-300
            scale[t] = total
            for j in range(k):
                alpha[t, j] /= total
            ll += np.log(total)

        # Scaled backward pass, using the same scale factors.
        for j in range(k):
            beta[n - 1, j] = 1.0
        for t in range(n - 2, -1, -1):
            for i in range(k):
                acc = 0.0
                for j in range(k):
                    acc += a[i, j] * emit[t + 1, j] * beta[t + 1, j]
                beta[t, i] = acc / scale[t + 1]

        # M-step accumulators.
        num_a = np.zeros((k, k))
        gamma_sum = np.zeros(k)
        gamma_sum_head = np.zeros(k)
        mu_num = np.zeros(k)
        for t in range(n):
            for j in range(k):
                g = alpha[t, j] * beta[t, j]
                gamma_sum[j] += g
                mu_num[j] += g * obs[t]
                if t < n - 1:
                    gamma_sum_head[j] += g
            if t < n - 1:
                for i in range(k):
                    for j in range(k):
                        num_a[i, j] += (
                            alpha[t, i] * a[i, j] * emit[t + 1, j] * beta[t + 1, j]
                        ) / scale[t + 1]

        for j in range(k):
            p0[j] = alpha[0, j] * beta[0, j]
        s = 0.0
        for j in range(k):
            s += p0[j]
        for j in range(k):
            p0[j] = max(p0[j] / s, 1e-12)

        for i in range(k):
            row = 0.0
            for j in range(k):
                num_a[i, j] = max(num_a[i, j] / max(gamma_sum_head[i], 1e-12), 1e-12)
                row += num_a[i, j]
            for j in range(k):
                a[i, j] = num_a[i, j] / row

        for j in range(k):
            w = max(gamma_sum[j], 1e-12)
            mu[j] = mu_num[j] / w
        for j in range(k):
            w = max(gamma_sum[j], 1e-12)
            acc = 0.0
            for t in range(n):
                d = obs[t] - mu[j]
                acc += alpha[t, j] * beta[t, j] * d * d
            var[j] = max(acc / w, var_floor)

        if abs(ll - prev_ll) < rel_tol * max(1.0, abs(ll)):
            converged = True
            break
        prev_ll = ll

    return mu, var, a, p0, ll, used, converged


@njit(cache=True)  # type: ignore[misc]
def rebalance_band_kernel(target: NDArray[np.float64], band: float) -> NDArray[np.float64]:
    """
    Apply a no-trade band: hold the previous weight until the target drifts.

    ``held[t] = target[t]`` when ``|target[t] - held[t-1]| >= band``, else
    ``held[t-1]``.  A NaN target is treated as "no opinion" and flattens the
    book, which is what the warm-up period should do.
    """
    n = target.shape[0]
    out = np.empty(n)
    current = 0.0
    for t in range(n):
        want = target[t]
        if not np.isfinite(want):
            current = 0.0
        elif abs(want - current) >= band:
            current = want
        out[t] = current
    return out
