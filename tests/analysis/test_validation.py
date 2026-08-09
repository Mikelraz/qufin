"""Purged/embargoed splits, triple-barrier labels, deflated Sharpe, trial ledger."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qufin.analysis.validation import (
    TrialLedger,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    matched_turnover_random_signals,
    probabilistic_sharpe_ratio,
    purged_walk_forward_splits,
    triple_barrier_labels,
)

# ---------------------------------------------------------------------------
# Purge / embargo
# ---------------------------------------------------------------------------


def _folds(**kw: int | bool) -> list:
    base: dict[str, int | bool] = {
        "train_size": 100,
        "test_size": 50,
        "step": 50,
        "embargo": 20,
        "purge": 10,
    }
    base.update(kw)
    n = int(base.pop("n", 500))  # type: ignore[arg-type]
    return list(purged_walk_forward_splits(n, **base))  # type: ignore[arg-type]


def test_train_always_precedes_test() -> None:
    for fold in _folds():
        assert int(fold.train.max()) < int(fold.test.min())


def test_gap_between_train_and_test_is_purge_plus_embargo() -> None:
    for fold in _folds(purge=10, embargo=20):
        gap = int(fold.test.min()) - int(fold.train.max()) - 1
        assert gap == 30
        assert fold.purged.size == 10
        assert fold.embargoed.size == 20


def test_purged_and_embargoed_indices_are_disjoint_from_both_sets() -> None:
    for fold in _folds():
        train = set(fold.train.tolist())
        test = set(fold.test.tolist())
        dropped = set(fold.purged.tolist()) | set(fold.embargoed.tolist())
        assert not (train & test)
        assert not (train & dropped)
        assert not (test & dropped)


def test_purged_indices_are_the_tail_of_the_training_window() -> None:
    fold = _folds(purge=10)[0]
    assert int(fold.purged.min()) == int(fold.train.max()) + 1
    assert int(fold.embargoed.min()) == int(fold.purged.max()) + 1


def test_zero_purge_and_embargo_leaves_train_adjacent_to_test() -> None:
    fold = _folds(purge=0, embargo=0)[0]
    assert int(fold.test.min()) == int(fold.train.max()) + 1
    assert fold.purged.size == 0
    assert fold.embargoed.size == 0


def test_test_windows_do_not_overlap_at_the_default_step() -> None:
    seen: set[int] = set()
    for fold in _folds():
        current = set(fold.test.tolist())
        assert not (seen & current)
        seen |= current


def test_expanding_window_grows_and_sliding_window_does_not() -> None:
    growing = _folds(expanding=True)
    sliding = _folds(expanding=False)
    assert growing[1].train.size > growing[0].train.size
    assert sliding[1].train.size == sliding[0].train.size
    assert int(sliding[1].train.min()) > int(sliding[0].train.min())


def test_a_longer_embargo_produces_fewer_folds() -> None:
    assert len(_folds(embargo=20)) > len(_folds(embargo=120))


def test_rejects_a_geometry_that_does_not_fit() -> None:
    with pytest.raises(ValueError, match="exceeds n"):
        list(purged_walk_forward_splits(100, train_size=80, test_size=50, embargo=10))


# ---------------------------------------------------------------------------
# Triple barrier
# ---------------------------------------------------------------------------


def test_upper_barrier_is_labelled_positive() -> None:
    prices = np.concatenate([[0.0], np.full(30, 0.05).cumsum()])
    res = triple_barrier_labels(prices, np.full(prices.size, 0.01), horizon=10)
    assert res.label[0] == 1
    assert res.touch[0] == 1  # the very first move already clears the barrier


def test_lower_barrier_is_labelled_negative() -> None:
    prices = np.concatenate([[0.0], np.full(30, -0.05).cumsum()])
    res = triple_barrier_labels(prices, np.full(prices.size, 0.01), horizon=10)
    assert res.label[0] == -1


def test_vertical_barrier_labels_zero_and_stops_at_the_horizon() -> None:
    prices = np.zeros(50)
    res = triple_barrier_labels(prices, np.full(50, 0.01), horizon=7)
    assert res.label[0] == 0
    assert res.touch[0] == 7
    assert res.realised[0] == pytest.approx(0.0)


def test_first_touch_wins_when_both_barriers_are_reachable() -> None:
    # Down first, then a much larger move up.
    prices = np.array([0.0, -0.05, 0.5, 0.5, 0.5])
    res = triple_barrier_labels(prices, np.full(5, 0.01), horizon=4)
    assert res.label[0] == -1
    assert res.touch[0] == 1


def test_barriers_scale_with_volatility_and_horizon() -> None:
    prices = np.zeros(40)
    res = triple_barrier_labels(prices, np.full(40, 0.02), horizon=9, upper_mult=1.5)
    assert res.upper[0] == pytest.approx(1.5 * 0.02 * 3.0)
    assert res.lower[0] == pytest.approx(1.0 * 0.02 * 3.0)


def test_final_bar_has_no_forward_window() -> None:
    prices = np.linspace(0.0, 1.0, 20)
    res = triple_barrier_labels(prices, np.full(20, 0.01), horizon=5)
    assert res.touch[-1] == -1
    assert not res.usable[-1]


def test_hit_rate_scores_only_directional_calls() -> None:
    prices = np.concatenate([[0.0], np.full(20, 0.05).cumsum()])
    res = triple_barrier_labels(prices, np.full(prices.size, 0.01), horizon=5)
    perfect = np.ones(prices.size)
    wrong = -np.ones(prices.size)
    assert res.hit_rate(perfect) == pytest.approx(1.0)
    assert res.hit_rate(wrong) == pytest.approx(0.0)
    # A flat signal takes no side anywhere, so there is nothing to score.
    assert math.isnan(res.hit_rate(np.zeros(prices.size)))


def test_nan_volatility_leaves_the_observation_unlabelled() -> None:
    vol = np.full(20, 0.01)
    vol[5] = np.nan
    res = triple_barrier_labels(np.linspace(0, 1, 20), vol, horizon=4)
    assert res.touch[5] == -1


# ---------------------------------------------------------------------------
# Deflated Sharpe
# ---------------------------------------------------------------------------


def test_expected_max_sharpe_grows_with_the_number_of_trials() -> None:
    values = [expected_max_sharpe(n, 0.04) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)
    assert expected_max_sharpe(1, 0.04) == 0.0


def test_expected_max_sharpe_is_zero_without_trial_dispersion() -> None:
    assert expected_max_sharpe(100, 0.0) == 0.0


def test_more_trials_deflate_the_same_returns() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.0008, 0.01, size=2000)
    few = deflated_sharpe_ratio(r, n_trials=1, trial_variance=0.05)
    many = deflated_sharpe_ratio(r, n_trials=500, trial_variance=0.05)
    assert many["dsr"] < few["dsr"]
    assert many["benchmark"] > few["benchmark"]
    assert few["sharpe"] == pytest.approx(many["sharpe"])


def test_a_worthless_strategy_fails_deflation() -> None:
    rng = np.random.default_rng(4)
    r = rng.normal(0.0, 0.01, size=1500)
    out = deflated_sharpe_ratio(r, n_trials=200, trial_variance=0.09)
    assert out["dsr"] < 0.5


def test_psr_is_a_probability_and_rises_with_the_sharpe() -> None:
    low = probabilistic_sharpe_ratio(0.01, n_obs=1000)
    high = probabilistic_sharpe_ratio(0.10, n_obs=1000)
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0
    assert high > low


def test_deflation_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError, match="zero variance"):
        deflated_sharpe_ratio(np.ones(100), n_trials=1, trial_variance=0.01)
    with pytest.raises(ValueError, match="at least 3"):
        deflated_sharpe_ratio(np.ones(2), n_trials=1, trial_variance=0.01)


# ---------------------------------------------------------------------------
# Trial ledger
# ---------------------------------------------------------------------------


def test_ledger_counts_distinct_configurations_once() -> None:
    ledger = TrialLedger()
    ledger.record({"a": 1, "b": 2}, 0.5)
    ledger.record({"b": 2, "a": 1}, 0.5)  # same config, different key order
    ledger.record({"a": 2, "b": 2}, 0.9)
    assert ledger.n_trials == 2


def test_ledger_variance_needs_two_trials() -> None:
    ledger = TrialLedger()
    ledger.record({"a": 1}, 0.5)
    assert math.isnan(ledger.variance())
    ledger.record({"a": 2}, 1.5)
    assert ledger.variance() == pytest.approx(0.5)


def test_ledger_feeds_the_deflation() -> None:
    ledger = TrialLedger()
    rng = np.random.default_rng(6)
    for i in range(30):
        ledger.record({"p": i}, float(rng.normal(0.2, 0.3)))
    r = rng.normal(0.0005, 0.01, size=1200)
    out = deflated_sharpe_ratio(r, n_trials=ledger.n_trials, trial_variance=ledger.variance())
    assert out["n_trials"] == 30.0
    assert out["benchmark"] > 0.0


# ---------------------------------------------------------------------------
# Random-sign benchmark
# ---------------------------------------------------------------------------


def test_surrogates_preserve_magnitude_and_direction_changes() -> None:
    rng = np.random.default_rng(7)
    s = np.tanh(rng.normal(0.0, 1.0, size=300))
    paths = matched_turnover_random_signals(s, n_paths=20, seed=1)
    assert paths.shape == (20, 300)

    original_flips = int(np.sum(np.diff(np.sign(s)) != 0))
    for p in paths:
        np.testing.assert_allclose(np.abs(p), np.abs(s), rtol=1e-12)
        assert int(np.sum(np.diff(np.sign(p)) != 0)) == original_flips


def test_surrogates_are_a_distribution_not_two_points() -> None:
    """
    Keeping the original flip *dates* would leave only two distinct sign paths,
    making the "benchmark distribution" a pair of points and its 95th percentile
    meaningless.  Randomising the flip times is what makes the null informative.
    """
    s = np.sign(np.sin(np.linspace(0, 40, 400)))
    paths = matched_turnover_random_signals(s, n_paths=40, seed=2)
    assert len({tuple(np.sign(p)) for p in paths}) > 20


def test_surrogates_do_not_reuse_the_original_flip_dates() -> None:
    s = np.sign(np.sin(np.linspace(0, 40, 400)))
    original = np.diff(np.sign(s)) != 0
    paths = matched_turnover_random_signals(s, n_paths=30, seed=3)
    identical = sum(bool(np.array_equal(np.diff(np.sign(p)) != 0, original)) for p in paths)
    assert identical == 0


def test_surrogate_generation_is_reproducible() -> None:
    s = np.tanh(np.linspace(-3, 3, 200))
    a = matched_turnover_random_signals(s, n_paths=5, seed=9)
    b = matched_turnover_random_signals(s, n_paths=5, seed=9)
    np.testing.assert_array_equal(a, b)
