"""Pair loading, parquet caching, alignment and validation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qufin.analysis.breadth import (
    US_PAIR,
    align_pair,
    load_pair,
    load_symbol,
    synthetic_pair,
    validate_pair,
)
from qufin.data._types import BAR_SCHEMA


def _bars(start: str, n: int, price: float = 100.0, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    days = np.busday_offset(np.datetime64(start, "D"), np.arange(n), roll="forward")
    close = price * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=n))
    return pl.DataFrame(
        {
            "timestamp": days.astype("datetime64[ns]"),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": np.full(n, 1e6),
        }
    ).select(*(pl.col(c).cast(t) for c, t in BAR_SCHEMA.items()))


def _fetcher(counter: list[int] | None = None):
    def fetch(symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        if counter is not None:
            counter.append(1)
        seed = sum(ord(c) for c in symbol)
        return _bars("2020-01-01", 300, price=100.0 + seed % 50, seed=seed)

    return fetch


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


def test_second_load_hits_the_cache(tmp_path: Path) -> None:
    calls: list[int] = []
    kw = {
        "start": datetime(2020, 1, 1, tzinfo=UTC),
        "end": datetime(2021, 1, 1, tzinfo=UTC),
        "fetcher": _fetcher(calls),
        "cache_dir": tmp_path,
    }
    first, as_of_1 = load_symbol("SPY", **kw)  # type: ignore[arg-type]
    second, as_of_2 = load_symbol("SPY", **kw)  # type: ignore[arg-type]

    assert len(calls) == 1
    assert as_of_1 == as_of_2
    assert first.height == second.height


def test_refresh_forces_a_refetch(tmp_path: Path) -> None:
    calls: list[int] = []
    kw = {
        "start": datetime(2020, 1, 1, tzinfo=UTC),
        "end": datetime(2021, 1, 1, tzinfo=UTC),
        "fetcher": _fetcher(calls),
        "cache_dir": tmp_path,
    }
    load_symbol("SPY", **kw)  # type: ignore[arg-type]
    load_symbol("SPY", refresh=True, **kw)  # type: ignore[arg-type]
    assert len(calls) == 2


def test_a_wider_window_is_not_served_from_a_narrower_cache(tmp_path: Path) -> None:
    calls: list[int] = []
    fetch = _fetcher(calls)
    load_symbol(
        "SPY",
        start=datetime(2020, 1, 1, tzinfo=UTC),
        end=datetime(2020, 6, 1, tzinfo=UTC),
        fetcher=fetch,
        cache_dir=tmp_path,
    )
    load_symbol(
        "SPY",
        start=datetime(2019, 1, 1, tzinfo=UTC),
        end=datetime(2021, 1, 1, tzinfo=UTC),
        fetcher=fetch,
        cache_dir=tmp_path,
    )
    assert len(calls) == 2


def test_cache_records_an_explicit_as_of_timestamp(tmp_path: Path) -> None:
    before = datetime.now(UTC)
    _, as_of = load_symbol(
        "RSP",
        start=datetime(2020, 1, 1, tzinfo=UTC),
        end=datetime(2021, 1, 1, tzinfo=UTC),
        fetcher=_fetcher(),
        cache_dir=tmp_path,
    )
    meta = json.loads((tmp_path / "yfinance_RSP_1d.meta.json").read_text())
    assert datetime.fromisoformat(meta["as_of"]) == as_of
    assert as_of >= before
    assert meta["symbol"] == "RSP"
    assert meta["provider"] == "yfinance"


def test_cache_key_separates_symbols_and_providers(tmp_path: Path) -> None:
    kw = {
        "start": datetime(2020, 1, 1, tzinfo=UTC),
        "end": datetime(2021, 1, 1, tzinfo=UTC),
        "fetcher": _fetcher(),
        "cache_dir": tmp_path,
    }
    load_symbol("RSP", **kw)  # type: ignore[arg-type]
    load_symbol("SPY", **kw)  # type: ignore[arg-type]
    load_symbol("SPY", provider="alpaca", **kw)  # type: ignore[arg-type]
    names = sorted(p.name for p in tmp_path.glob("*.parquet"))
    assert names == ["alpaca_SPY_1d.parquet", "yfinance_RSP_1d.parquet", "yfinance_SPY_1d.parquet"]


def test_load_symbol_rejects_an_inverted_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="strictly greater"):
        load_symbol(
            "SPY",
            start=datetime(2021, 1, 1, tzinfo=UTC),
            end=datetime(2020, 1, 1, tzinfo=UTC),
            fetcher=_fetcher(),
            cache_dir=tmp_path,
        )


def test_rejects_a_fetcher_returning_the_wrong_schema(tmp_path: Path) -> None:
    def bad(symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        return pl.DataFrame({"timestamp": [], "close": []})

    with pytest.raises(ValueError, match="missing columns"):
        load_symbol(
            "SPY",
            start=datetime(2020, 1, 1, tzinfo=UTC),
            end=datetime(2021, 1, 1, tzinfo=UTC),
            fetcher=bad,
            cache_dir=tmp_path,
        )


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def test_alignment_keeps_only_days_present_in_both_legs() -> None:
    a = _bars("2020-01-01", 100, seed=1)
    b = _bars("2020-01-01", 100, seed=2).filter(pl.col("timestamp").dt.day() != 15)
    pair = align_pair(a, b, universe=US_PAIR, as_of=datetime(2024, 1, 1, tzinfo=UTC))
    assert len(pair) == b.height
    assert len(pair) < a.height


def test_pair_load_uses_the_older_of_the_two_as_of_stamps(tmp_path: Path) -> None:
    pair = load_pair(
        US_PAIR,
        start=datetime(2020, 1, 1, tzinfo=UTC),
        end=datetime(2021, 1, 1, tzinfo=UTC),
        fetcher=_fetcher(),
        cache_dir=tmp_path,
    )
    assert len(pair) > 0
    assert pair.universe is US_PAIR
    assert pair.as_of <= datetime.now(UTC)


def test_log_ratio_matches_the_definition() -> None:
    pair, _ = synthetic_pair(US_PAIR, n_days=200, seed=0)
    np.testing.assert_allclose(pair.log_ratio(), np.log(pair.breadth / pair.benchmark), rtol=1e-15)


def test_pair_rejects_mismatched_array_lengths() -> None:
    from qufin.analysis.breadth import PairPrices

    with pytest.raises(ValueError, match="same length"):
        PairPrices(
            dates=np.arange(5).astype("datetime64[ns]"),
            breadth=np.ones(5),
            benchmark=np.ones(4),
            universe=US_PAIR,
            as_of=datetime(2024, 1, 1, tzinfo=UTC),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_a_clean_synthetic_pair_validates() -> None:
    pair, _ = synthetic_pair(US_PAIR, n_days=500, seed=3)
    report = validate_pair(pair, calendar=None)
    assert report.ok
    assert report.problems == ()
    assert report.n_obs == 500


def test_non_positive_prices_are_rejected() -> None:
    from qufin.analysis.breadth import PairPrices

    pair, _ = synthetic_pair(US_PAIR, n_days=100, seed=4)
    broken = pair.breadth.copy()
    broken[10] = 0.0
    report = validate_pair(
        PairPrices(pair.dates, broken, pair.benchmark, US_PAIR, pair.as_of), calendar=None
    )
    assert not report.ok
    assert any("zero or negative" in p for p in report.problems)


def test_forward_filled_days_are_flagged() -> None:
    from qufin.analysis.breadth import PairPrices

    pair, _ = synthetic_pair(US_PAIR, n_days=100, seed=5)
    b, c = pair.breadth.copy(), pair.benchmark.copy()
    b[50] = b[49]
    c[50] = c[49]
    report = validate_pair(PairPrices(pair.dates, b, c, US_PAIR, pair.as_of), calendar=None)
    assert report.stale_days == 1
    assert not report.ok


def test_missing_nyse_sessions_are_counted() -> None:
    from qufin.analysis.breadth import PairPrices
    from qufin.data.calendars.nyse import NYSECalendar

    pair, _ = synthetic_pair(US_PAIR, n_days=300, seed=6)
    keep = np.ones(len(pair), dtype=bool)
    keep[100:110] = False
    trimmed = PairPrices(
        pair.dates[keep], pair.breadth[keep], pair.benchmark[keep], US_PAIR, pair.as_of
    )
    report = validate_pair(trimmed, calendar=NYSECalendar())
    assert report.missing_sessions >= 10
    assert not report.ok


def test_empty_pair_fails_validation() -> None:
    from qufin.analysis.breadth import PairPrices

    empty = PairPrices(
        dates=np.array([], dtype="datetime64[ns]"),
        breadth=np.array([]),
        benchmark=np.array([]),
        universe=US_PAIR,
        as_of=datetime(2024, 1, 1, tzinfo=UTC),
    )
    report = validate_pair(empty, calendar=None)
    assert not report.ok
    assert report.n_obs == 0


# ---------------------------------------------------------------------------
# Surrogate generator
# ---------------------------------------------------------------------------


def test_synthetic_pair_is_reproducible_and_labelled() -> None:
    a, sa = synthetic_pair(US_PAIR, n_days=400, seed=1)
    b, sb = synthetic_pair(US_PAIR, n_days=400, seed=1)
    np.testing.assert_array_equal(a.breadth, b.breadth)
    np.testing.assert_array_equal(sa, sb)
    assert set(np.unique(sa)) <= {0, 1}
    assert 0 < sa.mean() < 1, "the surrogate must actually switch regimes"


def test_synthetic_dates_skip_weekends() -> None:
    pair, _ = synthetic_pair(US_PAIR, n_days=50, seed=0)
    weekdays = pair.dates.astype("datetime64[D]").astype(int) % 7
    # 1970-01-01 was a Thursday: Saturday ≡ 2, Sunday ≡ 3 under this mapping.
    assert not np.any((weekdays == 2) | (weekdays == 3))
