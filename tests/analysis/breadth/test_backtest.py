"""End-to-end backtest: timing contract, cost wiring and walk-forward geometry."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import (
    US_PAIR,
    BreadthConfig,
    KalmanConfig,
    RegimeConfig,
    SignalConfig,
    SizingConfig,
    ValidationConfig,
    build_report,
    run_backtest,
    run_walk_forward,
    synthetic_pair,
)
from qufin.analysis.validation import TrialLedger


def _fast_config(**kw: object) -> BreadthConfig:
    """A small but structurally identical configuration, for test runtime."""
    base: dict[str, object] = {
        "universe": US_PAIR,
        "kalman": KalmanConfig(sigma_halflife=20, sigma_min_periods=40),
        "regime": RegimeConfig(min_train=300, refit_every=60, n_init=2, max_iter=60),
        "signal": SignalConfig(),
        "sizing": SizingConfig(vol_halflife=20, vol_min_periods=20, kelly_warmup=60),
        "validation": ValidationConfig(
            train_size=300, test_size=100, step=100, embargo=100, purge=10
        ),
    }
    base.update(kw)
    return BreadthConfig(**base)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def paths():
    prices, _ = synthetic_pair(US_PAIR, n_days=1600, seed=17)
    return run_backtest(prices, _fast_config())


# ---------------------------------------------------------------------------
# Timing contract
# ---------------------------------------------------------------------------


def test_position_never_multiplies_its_own_bar_return(paths) -> None:
    """
    The invariant: a signal formed at t may only earn the return of t+1.
    """
    np.testing.assert_allclose(paths.positions.exposure[1:], paths.positions.held[:-1], rtol=1e-12)
    assert paths.positions.exposure[0] == 0.0
    np.testing.assert_allclose(
        paths.gross_return, paths.positions.exposure * paths.spread_return, rtol=1e-12
    )


def test_appending_future_bars_does_not_change_the_past() -> None:
    """
    The whole pipeline must be causal, not just its parts.  Re-running on a
    longer sample has to reproduce every earlier position exactly.
    """
    prices, _ = synthetic_pair(US_PAIR, n_days=1400, seed=23)
    cfg = _fast_config()
    full = run_backtest(prices, cfg)

    cut = 1000
    from qufin.analysis.breadth import PairPrices

    prefix = run_backtest(
        PairPrices(
            prices.dates[:cut],
            prices.breadth[:cut],
            prices.benchmark[:cut],
            prices.universe,
            prices.as_of,
        ),
        cfg,
    )
    for name in ("signal", "positions", "gross_return"):
        if name == "signal":
            a, b = prefix.signal.signal, full.signal.signal[:cut]
        elif name == "positions":
            a, b = prefix.positions.exposure, full.positions.exposure[:cut]
        else:
            a, b = prefix.gross_return, full.gross_return[:cut]
        np.testing.assert_allclose(
            a, b, rtol=1e-9, atol=1e-12, err_msg=f"{name} changed retroactively"
        )


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_net_is_gross_minus_the_full_cost_stack(paths) -> None:
    np.testing.assert_allclose(paths.net_return, paths.gross_return - paths.costs.total, rtol=1e-12)


def test_costs_are_charged_only_when_a_position_is_held(paths) -> None:
    flat = ~paths.active
    np.testing.assert_allclose(paths.costs.ter[flat], 0.0, atol=1e-18)
    np.testing.assert_allclose(paths.costs.borrow[flat], 0.0, atol=1e-18)


def test_net_is_worse_than_gross_on_average(paths) -> None:
    assert float(np.nanmean(paths.net_return)) < float(np.nanmean(paths.gross_return))


def test_frame_export_is_aligned_and_complete(paths) -> None:
    frame = paths.to_frame()
    assert frame.height == len(paths)
    for column in ("date", "z", "p_broad", "signal", "exposure", "net_return"):
        assert column in frame.columns


def test_all_series_share_the_price_index(paths) -> None:
    n = len(paths)
    for arr in (
        paths.trend.level,
        paths.trend.z,
        paths.regime.p_broad,
        paths.signal.signal,
        paths.positions.exposure,
        paths.costs.total,
        paths.net_return,
    ):
        assert arr.shape == (n,)


# ---------------------------------------------------------------------------
# Walk-forward and report
# ---------------------------------------------------------------------------


def test_walk_forward_scores_only_out_of_sample_bars() -> None:
    prices, _ = synthetic_pair(US_PAIR, n_days=1600, seed=31)
    cfg = _fast_config()
    ledger = TrialLedger()
    result = run_walk_forward(prices, cfg, ledger=ledger, label="test")

    assert result.folds.height >= 2
    assert ledger.n_trials == 1

    scored = np.isfinite(result.oos_net)
    # Nothing before the regime warm-up plus the first training window is scored.
    first_possible = cfg.regime.min_train + cfg.validation.train_size
    assert not np.any(scored[:first_possible])


def test_walk_forward_folds_advance_monotonically() -> None:
    prices, _ = synthetic_pair(US_PAIR, n_days=1800, seed=37)
    result = run_walk_forward(prices, _fast_config())
    starts = result.folds["test_start"].to_list()
    ends = result.folds["test_end"].to_list()
    assert starts == sorted(starts)
    for i in range(1, len(starts)):
        assert starts[i] > ends[i - 1]


def test_walk_forward_rejects_a_sample_too_short_for_one_fold() -> None:
    prices, _ = synthetic_pair(US_PAIR, n_days=700, seed=41)
    with pytest.raises(ValueError, match="cannot accommodate"):
        run_walk_forward(prices, _fast_config())


def test_report_builds_and_reports_gross_and_net(paths) -> None:
    ledger = TrialLedger()
    ledger.record(paths.config.describe(), 0.3, label="default")
    report = build_report(paths, ledger=ledger)

    streams = report.headline["stream"].to_list()
    assert "spread (gross)" in streams
    assert "spread (net)" in streams
    assert "SPY B&H" in streams and "RSP B&H" in streams
    assert set(report.costs) == {"trading", "ter", "borrow", "total"}
    assert report.conclusion
    assert "Sharpe" in str(report)


def test_report_by_year_and_by_regime_partition_the_sample(paths) -> None:
    ledger = TrialLedger()
    ledger.record(paths.config.describe(), 0.3)
    report = build_report(paths, ledger=ledger)

    active = int(paths.active.sum())
    assert int(report.by_year["n"].sum()) == active
    assert int(report.by_regime["n"].sum()) == active


def test_config_rejects_an_embargo_shorter_than_the_filters_memory() -> None:
    with pytest.raises(ValueError, match="effective memory"):
        BreadthConfig(
            kalman=KalmanConfig(sigma_halflife=63),
            validation=ValidationConfig(embargo=10),
        )


def test_config_describe_is_a_flat_hashable_map() -> None:
    described = _fast_config().describe()
    assert described["universe"] == "us"
    assert described["signal.gate_threshold"] == 1.5
    assert all(isinstance(v, (int, float, str)) for v in described.values())
