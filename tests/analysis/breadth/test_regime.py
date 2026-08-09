"""Expanding-window HMM: state recovery, label switching, and causality."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import RegimeConfig, canonicalise, filtered_regime_path
from qufin.markov.ghmm import GaussianHMMFit


def _cfg(**kw: float | int) -> RegimeConfig:
    base: dict[str, float | int] = {
        "min_train": 300,
        "refit_every": 60,
        "n_init": 3,
        "max_iter": 100,
        "seed": 11,
    }
    base.update(kw)
    return RegimeConfig(**base)  # type: ignore[arg-type]


def _two_regime_series(
    n: int = 900, seed: int = 0, up: float = 0.0016, down: float = -0.0016, vol: float = 0.0022
) -> tuple[np.ndarray, np.ndarray]:
    """Log ratio whose true hidden regime sequence is known."""
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype=int)
    states[0] = 1
    for t in range(1, n):
        states[t] = 1 - states[t - 1] if rng.random() < 0.004 else states[t - 1]
    dx = np.where(states == 1, up, down) + rng.normal(0.0, vol, size=n)
    return np.concatenate([[0.0], np.cumsum(dx)]), states


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_hmm_recovers_a_known_regime_sequence() -> None:
    x, states = _two_regime_series(n=1200, seed=2)
    path = filtered_regime_path(x, _cfg(min_train=400))

    usable = np.isfinite(path.p_broad)
    # p_broad[t] describes the move into price t, i.e. states[t-1].
    truth = np.concatenate([[states[0]], states])[: x.shape[0]]
    predicted = (path.p_broad[usable] > 0.5).astype(int)
    accuracy = float(np.mean(predicted == truth[usable]))
    assert accuracy > 0.85, f"online regime accuracy only {accuracy:.3f}"


def test_broad_state_has_the_higher_mean_at_every_refit() -> None:
    x, _ = _two_regime_series(n=1000, seed=4)
    path = filtered_regime_path(x, _cfg())
    assert path.n_refits > 3
    for f in path.fits:
        assert f.state_means[-1] > f.state_means[0]
        assert f.separation > 0.0


def test_probabilities_are_a_valid_distribution() -> None:
    x, _ = _two_regime_series(n=800, seed=6)
    path = filtered_regime_path(x, _cfg())
    usable = np.isfinite(path.p_states).all(axis=1)
    rows = path.p_states[usable]
    np.testing.assert_allclose(rows.sum(axis=1), 1.0, rtol=1e-10)
    assert rows.min() >= 0.0 and rows.max() <= 1.0


def test_no_probability_before_the_first_fit() -> None:
    cfg = _cfg(min_train=400)
    x, _ = _two_regime_series(n=900, seed=8)
    path = filtered_regime_path(x, cfg)
    assert np.all(np.isnan(path.p_broad[: cfg.min_train + 1]))
    assert np.isfinite(path.p_broad[cfg.min_train + 1])


# ---------------------------------------------------------------------------
# Label switching
# ---------------------------------------------------------------------------


def _model(means: list[float], variances: list[float]) -> GaussianHMMFit:
    k = len(means)
    return GaussianHMMFit(
        transition_matrix=np.array([[0.9, 0.1], [0.2, 0.8]]),
        means=np.array(means).reshape(k, 1),
        covars=np.array(variances).reshape(k, 1, 1),
        initial_probs=np.array([0.3, 0.7]),
        n_states=k,
        n_features=1,
        log_likelihood=-1.0,
        n_iter=5,
        converged=True,
    )


def test_canonicalise_sorts_states_by_mean() -> None:
    model, changed = canonicalise(_model([0.002, -0.002], [1e-6, 4e-6]))
    assert changed
    np.testing.assert_allclose(model.means[:, 0], [-0.002, 0.002])
    # Covariances, initial probabilities and the transition matrix must follow.
    np.testing.assert_allclose(model.covars[:, 0, 0], [4e-6, 1e-6])
    np.testing.assert_allclose(model.initial_probs, [0.7, 0.3])
    np.testing.assert_allclose(model.transition_matrix, np.array([[0.8, 0.2], [0.1, 0.9]]))


def test_canonicalise_is_a_noop_when_already_ordered() -> None:
    original = _model([-0.002, 0.002], [4e-6, 1e-6])
    model, changed = canonicalise(original)
    assert not changed
    assert model is original


def test_canonicalise_is_idempotent() -> None:
    once, _ = canonicalise(_model([0.002, -0.002], [1e-6, 4e-6]))
    twice, changed = canonicalise(once)
    assert not changed
    np.testing.assert_allclose(twice.means, once.means)


def test_canonicalisation_is_invariant_to_the_labels_em_happened_to_pick() -> None:
    """
    The direct statement of the label-switch guarantee: two fits that differ
    only by a permutation of their state labels must canonicalise to the same
    model, so the signal cannot depend on EM's arbitrary naming.
    """
    ordered = _model([-0.002, 0.002], [4e-6, 1e-6])
    permuted = GaussianHMMFit(
        transition_matrix=ordered.transition_matrix[np.ix_([1, 0], [1, 0])],
        means=ordered.means[[1, 0]],
        covars=ordered.covars[[1, 0]],
        initial_probs=ordered.initial_probs[[1, 0]],
        n_states=2,
        n_features=1,
        log_likelihood=ordered.log_likelihood,
        n_iter=ordered.n_iter,
        converged=True,
    )
    a, _ = canonicalise(ordered)
    b, flipped = canonicalise(permuted)
    assert flipped
    np.testing.assert_allclose(a.means, b.means)
    np.testing.assert_allclose(a.covars, b.covars)
    np.testing.assert_allclose(a.transition_matrix, b.transition_matrix)
    np.testing.assert_allclose(a.initial_probs, b.initial_probs)


def test_state_means_are_reported_in_original_units() -> None:
    """Fitting happens in standardised units; the reported means must not be."""
    x, _ = _two_regime_series(n=1000, seed=3, up=0.0016, down=-0.0016)
    path = filtered_regime_path(x, _cfg(min_train=400))
    means = path.fits[-1].state_means
    assert means[0] == pytest.approx(-0.0016, abs=6e-4)
    assert means[-1] == pytest.approx(0.0016, abs=6e-4)


def test_transition_matrix_recovers_the_true_persistence() -> None:
    x, _ = _two_regime_series(n=1400, seed=15)  # true switch probability 0.004
    path = filtered_regime_path(x, _cfg(min_train=500))
    persistence = path.fits[-1].persistence
    assert np.all(persistence > 0.97), f"states are not persistent: {persistence}"


def test_signal_does_not_flip_sign_at_refit_boundaries() -> None:
    """
    Unhandled label switching shows up as p_broad jumping across 0.5 exactly at
    a refit date.  With canonicalisation the probability path stays continuous.
    """
    cfg = _cfg(min_train=300, refit_every=40)
    x, _ = _two_regime_series(n=1200, seed=13)
    path = filtered_regime_path(x, cfg)

    boundaries = [f.applies_from + 1 for f in path.fits[1:]]
    jumps = [
        abs(path.p_broad[b] - path.p_broad[b - 1])
        for b in boundaries
        if b < x.shape[0] and np.isfinite(path.p_broad[b - 1])
    ]
    assert jumps, "expected several refit boundaries in the sample"
    assert max(jumps) < 0.5, f"probability jumped {max(jumps):.3f} at a refit boundary"


# ---------------------------------------------------------------------------
# Causality
# ---------------------------------------------------------------------------


def test_filtered_probability_uses_no_future_data() -> None:
    cfg = _cfg(min_train=300, refit_every=60)
    x, _ = _two_regime_series(n=900, seed=21)
    full = filtered_regime_path(x, cfg)

    for cut in (500, 640, 780):
        prefix = filtered_regime_path(x[:cut], cfg)
        np.testing.assert_allclose(
            prefix.p_broad[: prefix.p_broad.shape[0]],
            full.p_broad[:cut],
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"regime path changed retroactively when data past {cut} was added",
        )


def test_every_model_is_fit_strictly_before_the_bars_it_governs() -> None:
    cfg = _cfg(min_train=300, refit_every=60)
    x, _ = _two_regime_series(n=900, seed=22)
    path = filtered_regime_path(x, cfg)
    for f in path.fits:
        assert f.train_end <= f.applies_from
        assert f.applies_from < f.applies_to


def test_rejects_a_sample_too_short_to_fit() -> None:
    cfg = _cfg(min_train=300)
    with pytest.raises(ValueError, match="min_train"):
        filtered_regime_path(np.zeros(200), cfg)
