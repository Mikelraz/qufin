"""
Memory and stationarity diagnostics on the breadth log ratio.

These run *before* the strategy and can kill it on their own.  The reversion
claim requires ``X_t`` to be mean-reverting at the horizon actually traded; if
ADF cannot reject a unit root, KPSS rejects stationarity, and the Hurst exponent
sits above 0.5 across the horizons of interest, then the "buy the bottom of the
range" rule is fading a random walk with drift and no amount of parameter
tuning will fix it.

The horizon-resolved view matters more than any single test.  A series can be
mean-reverting over five years and trending over three months; a strategy that
rebalances daily against a quarterly stretch lives entirely in the second regime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ...timeseries.fractal import hurst
from ...timeseries.stationarity import adf, kpss, variance_ratio

__all__ = ["MemoryDiagnostics", "memory_diagnostics"]

_DEFAULT_HORIZONS: tuple[int, ...] = (5, 21, 63, 126, 252)
_DEFAULT_SCALE_BANDS: tuple[tuple[int, int], ...] = ((8, 63), (21, 252), (63, 756))


@dataclass(slots=True, frozen=True)
class MemoryDiagnostics:
    """
    Stationarity / long-memory evidence on ``X`` and ``ΔX``.

    Attributes
    ----------
    adf_stat, adf_p           ADF on ``X`` with a constant.  Null: unit root.
    kpss_stat, kpss_p         KPSS on ``X`` around a constant.  Null: stationary.
    adf_diff_p                ADF on ``ΔX`` — confirms ``X`` is I(1) rather than
                              something more exotic.
    hurst_by_band             ``H`` estimated over several scale bands, with the
                              R² of each log-log fit.  An ``H`` from a fit with
                              a poor R² is not an estimate, it is a number.
    variance_ratios           Lo–MacKinlay VR at each horizon.  VR > 1 means the
                              series trends at that horizon; VR < 1, reverts.
    half_life                 OU half-life implied by an AR(1) fit on ``X``;
                              ``inf`` when the AR(1) coefficient is >= 1.
    verdict                   One line stating whether the reversion claim is
                              supported at the traded horizon.
    """

    n_obs: int
    adf_stat: float
    adf_p: float
    kpss_stat: float
    kpss_p: float
    adf_diff_p: float
    hurst_by_band: pl.DataFrame
    variance_ratios: pl.DataFrame
    half_life: float
    verdict: str

    @property
    def mean_reverting(self) -> bool:
        """True only when ADF rejects *and* KPSS fails to reject at 5%."""
        return self.adf_p < 0.05 and self.kpss_p > 0.05

    def __str__(self) -> str:
        lines = [
            f"Memory diagnostics on the log ratio (n={self.n_obs})",
            f"  ADF  on X   : stat={self.adf_stat:+.3f}  p={self.adf_p:.4f}   (null: unit root)",
            f"  KPSS on X   : stat={self.kpss_stat:+.3f}  p={self.kpss_p:.4f}   (null: stationary)",
            f"  ADF  on ΔX  : p={self.adf_diff_p:.4f}",
            f"  AR(1) half-life: {self.half_life:.1f} bars",
            "  Hurst by scale band:",
        ]
        for row in self.hurst_by_band.iter_rows(named=True):
            lines.append(
                f"    {row['min_scale']:>4}-{row['max_scale']:<4} bars  "
                f"H={row['hurst']:.3f}  R²={row['r_squared']:.3f}  ({row['method']})"
            )
        lines.append("  Variance ratios:")
        for row in self.variance_ratios.iter_rows(named=True):
            lines.append(
                f"    q={row['horizon']:>4}  VR={row['vr']:.3f}  z={row['z_stat']:+.2f}  "
                f"p={row['p_value']:.4f}  → {row['reading']}"
            )
        lines.append(f"  VERDICT: {self.verdict}")
        return "\n".join(lines)


def _ar1_half_life(x: NDArray[np.float64]) -> float:
    """Half-life of an AR(1) fit ``x_t = a + b x_{t-1}``; ``inf`` if not reverting."""
    y = x[1:]
    lag = x[:-1]
    design = np.column_stack([np.ones_like(lag), lag])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    b = float(beta[1])
    if b >= 1.0 or b <= 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log(b))


def memory_diagnostics(
    x: NDArray[np.float64],
    *,
    horizons: tuple[int, ...] = _DEFAULT_HORIZONS,
    scale_bands: tuple[tuple[int, int], ...] = _DEFAULT_SCALE_BANDS,
    traded_horizon: int = 63,
) -> MemoryDiagnostics:
    """
    Run the full stationarity / memory battery on the log ratio.

    Parameters
    ----------
    x               Log-ratio series.
    horizons        Variance-ratio horizons, in bars.
    scale_bands     ``(min_scale, max_scale)`` windows for the Hurst fits.
    traded_horizon  The horizon the strategy actually holds over; the verdict is
                    written about *this* horizon, not about the sample average.

    Returns
    -------
    MemoryDiagnostics
    """
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    n = arr.shape[0]
    if n < 100:
        raise ValueError("need at least 100 observations for the diagnostics battery")

    adf_res = adf(arr, regression="c")
    kpss_res = kpss(arr, regression="c")
    dx = np.diff(arr)
    adf_diff = adf(dx, regression="c")

    rows: list[dict[str, object]] = []
    for lo, hi in scale_bands:
        if hi >= n // 2:
            continue
        for method in ("rs", "dfa"):
            # Both estimators take the *increment* series: DFA integrates its
            # input internally, so feeding it the level would return α = H + 1
            # and put the two rows on incomparable scales.
            res = hurst(dx, method=method, min_scale=lo, max_scale=hi)
            rows.append(
                {
                    "method": method,
                    "min_scale": lo,
                    "max_scale": hi,
                    "hurst": res.exponent,
                    "r_squared": res.r_squared,
                }
            )
    hurst_frame = (
        pl.DataFrame(rows)
        if rows
        else pl.DataFrame(
            schema={
                "method": pl.String,
                "min_scale": pl.Int64,
                "max_scale": pl.Int64,
                "hurst": pl.Float64,
                "r_squared": pl.Float64,
            }
        )
    )

    vr_rows: list[dict[str, object]] = []
    for q in horizons:
        if q >= n // 4:
            continue
        # Lo-MacKinlay is defined on increments: VR(q) compares the variance of
        # q-bar sums of ΔX to q times the one-bar variance.
        vr = variance_ratio(dx, q=q)
        reading = "trending" if vr.stat > 1.0 else "reverting"
        if vr.p_value > 0.05:
            reading = "random walk (not rejected)"
        vr_rows.append(
            {
                "horizon": q,
                "vr": vr.stat,
                "z_stat": vr.z_stat,
                "p_value": vr.p_value,
                "reading": reading,
            }
        )
    vr_frame = pl.DataFrame(vr_rows)

    half_life = _ar1_half_life(arr)

    traded_vr = [r for r in vr_rows if int(r["horizon"]) == traded_horizon]  # type: ignore[arg-type]
    verdict = _write_verdict(
        adf_p=float(adf_res.p_value),
        kpss_p=float(kpss_res.p_value),
        half_life=half_life,
        traded_horizon=traded_horizon,
        traded_vr=float(traded_vr[0]["vr"]) if traded_vr else float("nan"),  # type: ignore[arg-type]
        traded_p=float(traded_vr[0]["p_value"]) if traded_vr else float("nan"),  # type: ignore[arg-type]
        n_obs=n,
    )

    return MemoryDiagnostics(
        n_obs=n,
        adf_stat=float(adf_res.stat),
        adf_p=float(adf_res.p_value),
        kpss_stat=float(kpss_res.stat),
        kpss_p=float(kpss_res.p_value),
        adf_diff_p=float(adf_diff.p_value),
        hurst_by_band=hurst_frame,
        variance_ratios=vr_frame,
        half_life=half_life,
        verdict=verdict,
    )


def _write_verdict(
    *,
    adf_p: float,
    kpss_p: float,
    half_life: float,
    traded_horizon: int,
    traded_vr: float,
    traded_p: float,
    n_obs: int,
) -> str:
    """Turn the test battery into one sentence a reader cannot misread."""
    unit_root = adf_p >= 0.05
    non_stationary = kpss_p < 0.05
    slow = not np.isfinite(half_life) or half_life > n_obs / 4.0

    if unit_root and non_stationary:
        base = (
            "X behaves as a unit-root process over this sample (ADF fails to reject, "
            "KPSS rejects stationarity). The reversion claim is NOT supported"
        )
    elif unit_root:
        base = "ADF cannot reject a unit root in X; the reversion claim is unsupported"
    elif non_stationary:
        base = (
            "ADF rejects a unit root but KPSS also rejects stationarity — the tests "
            "disagree, so the reversion claim is at best fragile"
        )
    else:
        base = "Both tests point to a stationary X; the reversion claim survives this stage"

    if slow:
        base += (
            f"; the AR(1) half-life ({half_life:.0f} bars) is long relative to the "
            f"sample, so any reversion is far slower than the {traded_horizon}-bar "
            "horizon being traded"
        )
    if np.isfinite(traded_vr):
        direction = "trending" if traded_vr > 1.0 else "reverting"
        significance = "significantly" if traded_p < 0.05 else "not significantly"
        base += (
            f". At the traded horizon (q={traded_horizon}) the variance ratio is "
            f"{traded_vr:.2f} — {direction}, {significance} different from 1"
        )
    return base + "."
