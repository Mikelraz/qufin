"""Cost accrual arithmetic — the numbers that decide whether the study lives."""

from __future__ import annotations

import numpy as np
import pytest

from qufin.analysis.breadth import US_PAIR, UniverseSpec, accrual_days, spread_costs
from qufin.analysis.breadth._types import CALENDAR_DAYS

_FLAT = UniverseSpec(
    name="test",
    breadth_symbol="EW",
    benchmark_symbol="CW",
    breadth_ter=0.0020,
    benchmark_ter=0.0009,
    commission_bps=1.0,
    half_spread_bps=2.0,
    breadth_borrow_bps=100.0,
    benchmark_borrow_bps=50.0,
)


# ---------------------------------------------------------------------------
# TER — the structural headwind
# ---------------------------------------------------------------------------


def test_ter_drag_over_a_year_equals_the_expense_differential() -> None:
    """A book held fully long breadth for a year pays exactly ter_breadth - ter_benchmark."""
    w = np.ones(365)
    costs = spread_costs(w, _FLAT, days=np.ones(365))
    assert float(np.sum(costs.ter)) == pytest.approx(0.0011, rel=1e-12)


def test_us_pair_ter_drag_is_about_eleven_basis_points() -> None:
    assert US_PAIR.ter_drag == pytest.approx(0.001055, abs=1e-9)
    w = np.ones(365)
    annual = float(np.sum(spread_costs(w, US_PAIR, days=np.ones(365)).ter))
    assert 0.0010 < annual < 0.0012


def test_short_breadth_earns_the_ter_differential_back() -> None:
    w = np.full(365, -1.0)
    costs = spread_costs(w, _FLAT, days=np.ones(365))
    assert float(np.sum(costs.ter)) == pytest.approx(-0.0011, rel=1e-12)


def test_ter_scales_linearly_with_gross_exposure() -> None:
    days = np.ones(100)
    half = spread_costs(np.full(100, 0.5), _FLAT, days=days)
    full = spread_costs(np.ones(100), _FLAT, days=days)
    np.testing.assert_allclose(2.0 * half.ter, full.ter, rtol=1e-12)


def test_ter_accrues_over_calendar_days_not_bars() -> None:
    """A weekend gap must cost three days of fees, not one."""
    w = np.ones(2)
    weekday = spread_costs(w, _FLAT, days=np.array([1.0, 1.0]))
    weekend = spread_costs(w, _FLAT, days=np.array([1.0, 3.0]))
    assert weekend.ter[1] == pytest.approx(3.0 * weekday.ter[1], rel=1e-12)


# ---------------------------------------------------------------------------
# Trading
# ---------------------------------------------------------------------------


def test_trading_cost_charges_both_legs_on_traded_notional() -> None:
    w = np.array([0.0, 1.0, 1.0, 0.0])
    costs = spread_costs(w, _FLAT, days=np.ones(4))
    per_unit = 2.0 * (1.0 + 2.0) * 1e-4  # two legs × (commission + half-spread)
    np.testing.assert_allclose(costs.trading, [0.0, per_unit, 0.0, per_unit], rtol=1e-12)


def test_holding_a_position_costs_nothing_to_trade() -> None:
    costs = spread_costs(np.full(50, 0.7), _FLAT, days=np.ones(50))
    assert float(np.sum(costs.trading[1:])) == pytest.approx(0.0)


def test_trading_cost_is_symmetric_in_direction() -> None:
    up = spread_costs(np.array([0.0, 0.5]), _FLAT, days=np.ones(2))
    down = spread_costs(np.array([0.0, -0.5]), _FLAT, days=np.ones(2))
    assert up.trading[1] == pytest.approx(down.trading[1])


# ---------------------------------------------------------------------------
# Borrow
# ---------------------------------------------------------------------------


def test_borrow_uses_the_rate_of_whichever_leg_is_short() -> None:
    days = np.array([CALENDAR_DAYS])
    long_breadth = spread_costs(np.array([1.0]), _FLAT, days=days)
    short_breadth = spread_costs(np.array([-1.0]), _FLAT, days=days)
    # Long breadth shorts the cheap benchmark; short breadth shorts the dear leg.
    assert long_breadth.borrow[0] == pytest.approx(0.0050, rel=1e-12)
    assert short_breadth.borrow[0] == pytest.approx(0.0100, rel=1e-12)


def test_borrow_is_never_negative() -> None:
    rng = np.random.default_rng(0)
    w = rng.normal(0.0, 1.0, size=500)
    costs = spread_costs(w, _FLAT, days=np.ones(500))
    assert float(costs.borrow.min()) >= 0.0


# ---------------------------------------------------------------------------
# Totals and day counts
# ---------------------------------------------------------------------------


def test_total_is_the_sum_of_the_components() -> None:
    rng = np.random.default_rng(1)
    w = rng.normal(0.0, 0.8, size=300)
    costs = spread_costs(w, _FLAT, days=np.ones(300))
    np.testing.assert_allclose(costs.total, costs.trading + costs.ter + costs.borrow, rtol=1e-12)


def test_a_flat_book_costs_nothing() -> None:
    costs = spread_costs(np.zeros(100), _FLAT, days=np.ones(100))
    np.testing.assert_allclose(costs.total, 0.0)


def test_accrual_days_counts_weekends() -> None:
    dates = np.array(
        ["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"], dtype="datetime64[ns]"
    )
    np.testing.assert_allclose(accrual_days(dates), [1.0, 1.0, 3.0, 1.0])


def test_annualised_breakdown_matches_the_per_bar_mean() -> None:
    w = np.ones(252)
    costs = spread_costs(w, _FLAT, days=np.full(252, CALENDAR_DAYS / 252.0))
    ann = costs.annualised()
    assert ann["ter"] == pytest.approx(0.0011, rel=1e-9)
    assert ann["borrow"] == pytest.approx(0.0050, rel=1e-9)
    assert ann["total"] == pytest.approx(ann["trading"] + ann["ter"] + ann["borrow"])


def test_rejects_a_mismatched_day_count() -> None:
    with pytest.raises(ValueError, match="days must have shape"):
        spread_costs(np.ones(10), _FLAT, days=np.ones(9))
