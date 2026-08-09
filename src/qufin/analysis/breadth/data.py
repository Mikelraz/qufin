"""
Price loading, parquet caching and validation for a breadth pair.

The vendor is injected as a ``DailyFetcher`` callable so the analytics never
import a network client; :func:`yfinance_fetcher` supplies the default binding
to :mod:`qufin.data.vendors.yfinance`.  Every fetch is cached to
``<cache_dir>/<provider>_<symbol>_<interval>.parquet`` with the as-of timestamp
stored alongside the bars, so a re-run either reuses the exact prices of the
earlier run or records that the vendor restated them.

Validation is deliberately strict.  A silently-missing session or a stale
forward-filled price shows up in the log ratio as a spurious zero-return day,
which biases every volatility estimate downwards and every reversion test
towards significance.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeAlias

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ...data._types import BAR_SCHEMA
from ...data.calendars.nyse import NYSECalendar
from ._types import PairPrices, UniverseSpec

#: ``(symbol, start, end) -> DataFrame`` conforming to ``BAR_SCHEMA``.
DailyFetcher: TypeAlias = Callable[[str, datetime, datetime], pl.DataFrame]

_CACHE_VERSION = 1


@dataclass(slots=True, frozen=True)
class PairValidation:
    """
    Outcome of :func:`validate_pair`.

    ``ok`` is True only when ``problems`` is empty.  ``missing_sessions`` counts
    NYSE trading days inside the sample that have no bar, and ``stale_days``
    counts days where *both* legs printed an identical close to the previous
    day — the fingerprint of a forward-filled holiday.
    """

    ok: bool
    n_obs: int
    start: datetime | None
    end: datetime | None
    missing_sessions: int
    stale_days: int
    problems: tuple[str, ...]

    def __str__(self) -> str:
        head = "OK" if self.ok else "FAILED"
        if self.start is not None and self.end is not None:
            title = (
                f"PairValidation[{head}] n={self.n_obs} {self.start:%Y-%m-%d} → {self.end:%Y-%m-%d}"
            )
        else:
            title = f"PairValidation[{head}] n={self.n_obs}"
        lines = [
            title,
            f"  missing NYSE sessions : {self.missing_sessions}",
            f"  stale (both legs) days: {self.stale_days}",
        ]
        lines.extend(f"  ! {p}" for p in self.problems)
        return "\n".join(lines)


def yfinance_fetcher(*, auto_adjust: bool = True) -> DailyFetcher:
    """
    Bind the repo's yfinance vendor as a :data:`DailyFetcher`.

    ``auto_adjust=True`` gives split- and dividend-adjusted closes, which is what
    the log ratio needs: an unadjusted ratio jumps on every ex-dividend date and
    the two funds do not distribute on the same schedule.
    """

    def fetch(symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        from ...data.vendors.yfinance import load_ohlc

        bars = load_ohlc(symbol, start=start, end=end, interval="1d", auto_adjust=auto_adjust)
        return bars.data

    return fetch


def _cache_path(cache_dir: Path, provider: str, symbol: str, interval: str) -> Path:
    return cache_dir / f"{provider}_{symbol.upper()}_{interval}.parquet"


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def load_symbol(
    symbol: str,
    *,
    start: datetime,
    end: datetime,
    fetcher: DailyFetcher,
    cache_dir: Path | str | None = None,
    provider: str = "yfinance",
    interval: str = "1d",
    refresh: bool = False,
) -> tuple[pl.DataFrame, datetime]:
    """
    Fetch one symbol's daily bars, using the parquet cache when it covers the span.

    Returns the bars and the as-of timestamp they were fetched at.  A cached
    file is reused only when it spans the whole requested window; a partial
    cache is refetched rather than stitched, because a vendor that restated
    adjustments mid-window would otherwise leave a discontinuity in the middle
    of the series.
    """
    if end <= start:
        raise ValueError("end must be strictly greater than start")

    path: Path | None = None
    if cache_dir is not None:
        path = _cache_path(Path(cache_dir), provider, symbol, interval)

    sidecar = _sidecar_path(path) if path is not None else None
    if (
        path is not None
        and path.exists()
        and sidecar is not None
        and sidecar.exists()
        and not refresh
    ):
        meta: dict[str, str] = json.loads(sidecar.read_text())
        # Coverage is judged against the window that was *requested* when the
        # cache was written, not the bars that came back: the vendor legitimately
        # returns nothing for the days before a fund's inception.
        covered = (
            int(meta.get("version", 0)) == _CACHE_VERSION
            and datetime.fromisoformat(meta["start"]) <= start
            and datetime.fromisoformat(meta["end"]) >= end
        )
        if covered:
            window = pl.read_parquet(path).filter(
                pl.col("timestamp").is_between(start, end, closed="left")
            )
            return window, datetime.fromisoformat(meta["as_of"])

    as_of = _now()
    fetched = fetcher(symbol, start, end)
    missing = set(BAR_SCHEMA) - set(fetched.columns)
    if missing:
        raise ValueError(f"fetcher returned a frame missing columns {sorted(missing)}")
    fetched = fetched.select(
        *(pl.col(name).cast(dtype) for name, dtype in BAR_SCHEMA.items())
    ).sort("timestamp")

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fetched.write_parquet(path)
        # Everything the vendor returned goes to disk, but only the requested
        # window is returned — otherwise a cache hit and a cache miss would
        # hand back different frames for the same call.
        _sidecar_path(path).write_text(
            json.dumps(
                {
                    "version": _CACHE_VERSION,
                    "provider": provider,
                    "symbol": symbol.upper(),
                    "interval": interval,
                    "as_of": as_of.isoformat(),
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "n_rows": fetched.height,
                },
                indent=2,
            )
        )
    return fetched.filter(pl.col("timestamp").is_between(start, end, closed="left")), as_of


def _now() -> datetime:
    return datetime.now(UTC)


def load_pair(
    universe: UniverseSpec,
    *,
    start: datetime,
    end: datetime,
    fetcher: DailyFetcher | None = None,
    cache_dir: Path | str | None = None,
    provider: str = "yfinance",
    refresh: bool = False,
) -> PairPrices:
    """
    Load and inner-join both legs of ``universe`` onto a common date index.

    The join is an inner join on the bar timestamp: a day either has both legs
    or it is dropped.  Carrying a one-legged day would inject a fictitious
    spread return on the following bar.
    """
    fetch = fetcher if fetcher is not None else yfinance_fetcher()

    breadth, as_of_b = load_symbol(
        universe.breadth_symbol,
        start=start,
        end=end,
        fetcher=fetch,
        cache_dir=cache_dir,
        provider=provider,
        refresh=refresh,
    )
    benchmark, as_of_c = load_symbol(
        universe.benchmark_symbol,
        start=start,
        end=end,
        fetcher=fetch,
        cache_dir=cache_dir,
        provider=provider,
        refresh=refresh,
    )
    return align_pair(breadth, benchmark, universe=universe, as_of=min(as_of_b, as_of_c))


def align_pair(
    breadth: pl.DataFrame,
    benchmark: pl.DataFrame,
    *,
    universe: UniverseSpec,
    as_of: datetime,
) -> PairPrices:
    """Inner-join two bar frames on ``timestamp`` and return their closes."""
    joined = (
        breadth.select("timestamp", pl.col("close").alias("breadth"))
        .join(
            benchmark.select("timestamp", pl.col("close").alias("benchmark")),
            on="timestamp",
            how="inner",
        )
        .sort("timestamp")
        .drop_nulls()
    )
    return PairPrices(
        dates=joined["timestamp"].to_numpy(),
        breadth=joined["breadth"].to_numpy().astype(np.float64, copy=False),
        benchmark=joined["benchmark"].to_numpy().astype(np.float64, copy=False),
        universe=universe,
        as_of=as_of,
    )


def validate_pair(
    prices: PairPrices,
    *,
    calendar: NYSECalendar | None = None,
    max_missing_sessions: int = 0,
) -> PairValidation:
    """
    Check a loaded pair for the failure modes that quietly corrupt the study.

    Parameters
    ----------
    prices                Pair to check.
    calendar              Session calendar for the gap test.  Defaults to NYSE;
                          pass ``None`` to skip the session check (the UCITS pair
                          trades on European venues whose holidays differ).
    max_missing_sessions  Tolerance for the gap test.  Zero is the right default
                          for a daily US-listed pair.

    Returns
    -------
    PairValidation
    """
    problems: list[str] = []
    n = len(prices)
    if n == 0:
        return PairValidation(False, 0, None, None, 0, 0, ("no observations",))

    if np.any(~np.isfinite(prices.breadth)) or np.any(~np.isfinite(prices.benchmark)):
        problems.append("non-finite prices present")
    if np.any(prices.breadth <= 0.0) or np.any(prices.benchmark <= 0.0):
        problems.append("zero or negative prices present")

    dates = prices.dates
    if n >= 2 and not np.all(np.diff(dates.astype("datetime64[ns]")) > np.timedelta64(0, "ns")):
        problems.append("dates are not strictly increasing")

    start = _to_datetime(dates[0])
    end = _to_datetime(dates[-1])

    missing = 0
    if calendar is not None:
        sessions = calendar.sessions(start.date(), end.date())
        expected = set(sessions["date"].to_list())
        have = {_to_datetime(d).date() for d in dates}
        missing = len(expected - have)
        if missing > max_missing_sessions:
            problems.append(
                f"{missing} NYSE session(s) in [{start:%Y-%m-%d}, {end:%Y-%m-%d}] have no bar"
            )

    stale = 0
    if n >= 2:
        stale = int(np.sum((np.diff(prices.breadth) == 0.0) & (np.diff(prices.benchmark) == 0.0)))
        if stale > 0:
            problems.append(f"{stale} day(s) where both legs repeated the previous close")

    return PairValidation(
        ok=not problems,
        n_obs=n,
        start=start,
        end=end,
        missing_sessions=missing,
        stale_days=stale,
        problems=tuple(problems),
    )


def _to_datetime(value: np.datetime64) -> datetime:
    stamp: datetime = value.astype("datetime64[us]").item()
    return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp


def synthetic_pair(
    universe: UniverseSpec,
    *,
    n_days: int = 3_000,
    seed: int = 0,
    start: datetime | None = None,
    persistence: float = 0.985,
    regime_switch_prob: float = 0.006,
    broad_drift: float = 3.5e-4,
    narrow_drift: float = -3.5e-4,
    spread_vol: float = 0.0032,
    market_vol: float = 0.011,
) -> tuple[PairPrices, NDArray[np.int_]]:
    """
    Build a surrogate pair with a *known* regime sequence.

    Used by the tests (the HMM must recover the hidden states) and by the study
    script when the vendor is unreachable.  The generator embeds the stylised
    facts the thesis relies on — two persistent drift regimes and a slow
    mean-reverting component — so it is a *best case* for the strategy, not a
    realistic sample.  Results computed on it say whether the machinery works,
    never whether the edge is real.

    Returns
    -------
    (prices, states)
        ``states[t] == 1`` marks a broadening day, ``0`` a narrowing day.
    """
    rng = np.random.default_rng(seed)
    states = np.empty(n_days, dtype=np.int_)
    states[0] = 1
    switches = rng.random(n_days) < regime_switch_prob
    for t in range(1, n_days):
        states[t] = 1 - states[t - 1] if switches[t] else states[t - 1]

    drift = np.where(states == 1, broad_drift, narrow_drift)

    # Slow OU component so the log ratio is not a pure random walk with drift —
    # this is what the reversion claim would need in order to be true.
    ou = np.empty(n_days)
    ou[0] = 0.0
    ou_shocks = rng.normal(0.0, spread_vol, size=n_days)
    for t in range(1, n_days):
        ou[t] = persistence * ou[t - 1] + ou_shocks[t]

    x = np.cumsum(drift) + ou
    market = np.cumsum(rng.normal(2.8e-4, market_vol, size=n_days))

    benchmark = 100.0 * np.exp(market)
    breadth = benchmark * np.exp(x - x[0])

    origin = start if start is not None else datetime(2003, 5, 1, tzinfo=UTC)
    # Business days, so weekend gaps exercise the calendar-day fee accrual.
    days = np.busday_offset(np.datetime64(origin.date(), "D"), np.arange(n_days), roll="forward")
    dates = days.astype("datetime64[ns]")
    prices = PairPrices(
        dates=dates,
        breadth=breadth,
        benchmark=benchmark,
        universe=universe,
        as_of=datetime(2000, 1, 1, tzinfo=UTC),
    )
    return prices, states
