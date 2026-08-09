"""
Frictions on a dollar-neutral equal-weight / cap-weight spread.

Four components, all expressed as a return drag per bar on a book with gross
exposure ``|w|`` per leg:

**Trading.**  ``|Δw|`` of notional changes hands on *each* leg, so a one-unit
change in the spread weight trades two units of notional.  Commission and
half-spread are charged on traded notional only.

**TER.**  The structural one.  Holding the equal-weight fund costs
``breadth_ter`` a year and shorting the cap-weight fund *earns* back
``benchmark_ter`` (the short position accrues the fee the long holder pays), so
a long-breadth book pays the difference and a short-breadth book collects it.
Net drag is ``(breadth_ter - benchmark_ter) * w`` — signed by ``w``, not by
``|w|``.  For RSP/SPY that is ~11bp a year of permanent headwind on the long
side, which is a large fraction of any plausible gross edge.

**Borrow.**  The short leg is the cap-weight fund when ``w > 0`` and the
equal-weight fund when ``w < 0``; the two carry different rates, so the cost is
asymmetric.  Charged on ``|w|``.

**Financing** is deliberately excluded.  A dollar-neutral book funds the long
leg with the short proceeds, so beyond the borrow spread there is no net
carry to model, and inventing one would flatter or penalise the result
arbitrarily.

TER and borrow accrue on *calendar* days — a position held over a weekend pays
three days of fees, not one — so both take an explicit day-count array.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._types import CALENDAR_DAYS, TRADING_DAYS, UniverseSpec

__all__ = ["CostBreakdown", "accrual_days", "spread_costs"]


@dataclass(slots=True, frozen=True)
class CostBreakdown:
    """Per-bar return drag by source, all arrays shape ``(T,)`` and >= 0 except ``ter``."""

    trading: NDArray[np.float64]
    ter: NDArray[np.float64]
    borrow: NDArray[np.float64]
    total: NDArray[np.float64]

    def annualised(self, periods_per_year: float = TRADING_DAYS) -> dict[str, float]:
        """Mean drag per source, annualised — the numbers that go in the report."""
        return {
            "trading": float(np.nanmean(self.trading) * periods_per_year),
            "ter": float(np.nanmean(self.ter) * periods_per_year),
            "borrow": float(np.nanmean(self.borrow) * periods_per_year),
            "total": float(np.nanmean(self.total) * periods_per_year),
        }

    def __len__(self) -> int:
        return int(self.total.shape[0])


def accrual_days(dates: NDArray[np.datetime64]) -> NDArray[np.float64]:
    """
    Calendar days between consecutive bars, for fee accrual.

    The first bar accrues one day (nothing was held before it).  Weekend and
    holiday gaps come out as 3 and 4, which is the point: a Friday position pays
    the weekend.
    """
    if dates.shape[0] == 0:
        return np.empty(0)
    deltas = np.diff(dates.astype("datetime64[D]")).astype(np.float64)
    return np.concatenate([[1.0], np.maximum(deltas, 0.0)])


def spread_costs(
    weights: NDArray[np.float64],
    universe: UniverseSpec,
    *,
    days: NDArray[np.float64] | None = None,
) -> CostBreakdown:
    """
    Cost accrual for a held-weight path.

    Parameters
    ----------
    weights   Gross spread exposure actually held over each bar, shape ``(T,)``.
              ``weights[t]`` is the position in force *during* bar ``t``, so it
              must already be lagged relative to the signal.
    universe  Supplies the fee schedule.
    days      Calendar days to accrue per bar (see :func:`accrual_days`).
              Defaults to a flat ``365/252`` per bar.

    Returns
    -------
    CostBreakdown
        ``ter`` is signed: negative entries are a genuine credit earned by a
        short-breadth position, not an error.
    """
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    if w.ndim != 1:
        raise ValueError(f"expected a 1-D weight path, got shape {w.shape}")
    n = w.shape[0]

    if days is None:
        acc = np.full(n, CALENDAR_DAYS / TRADING_DAYS)
    else:
        acc = np.ascontiguousarray(np.asarray(days, dtype=np.float64))
        if acc.shape != (n,):
            raise ValueError(f"days must have shape {(n,)}, got {acc.shape}")

    traded = np.abs(np.diff(w, prepend=0.0))
    per_leg_bps = universe.commission_bps + universe.half_spread_bps
    trading = traded * 2.0 * per_leg_bps * 1e-4

    ter = universe.ter_drag * w * acc / CALENDAR_DAYS

    # Long breadth ⇒ short the benchmark; short breadth ⇒ short the breadth leg.
    borrow_rate = np.where(w >= 0.0, universe.benchmark_borrow_bps, universe.breadth_borrow_bps)
    borrow = np.abs(w) * borrow_rate * 1e-4 * acc / CALENDAR_DAYS

    return CostBreakdown(
        trading=trading,
        ter=ter,
        borrow=borrow,
        total=trading + ter + borrow,
    )
