"""
Tests for the volatility-index loaders.

The vendor call is stubbed rather than hitting the network, so these cover the
alignment, ordering and join semantics this module is actually responsible for.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from qufin.data._types import OHLCV
from qufin.volatility.data import yfinance as vol_yf


def _fake_bars(symbol: str, n: int, base: float, *, skip: int = 0) -> OHLCV:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    ts = [start + timedelta(days=i) for i in range(n) if i % (skip + 1) == 0]
    closes = [base + i for i in range(len(ts))]
    return OHLCV.from_records(
        pl.DataFrame(
            {
                "timestamp": ts,
                "open": closes,
                "high": closes,
                "low": closes,
                "close": closes,
                "volume": [0.0] * len(ts),
            }
        ),
        symbol=symbol,
    )


@pytest.fixture
def stub_vendor(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Replace the yfinance call; ^VIX3M is served with every other day missing."""
    calls: dict[str, int] = {}

    def fake_load_ohlc(symbol: str, **kwargs: object) -> OHLCV:
        calls[symbol] = calls.get(symbol, 0) + 1
        return _fake_bars(symbol, 20, 15.0, skip=1 if symbol == "^VIX3M" else 0)

    monkeypatch.setattr(vol_yf, "load_ohlc", fake_load_ohlc)
    return calls


def test_load_vol_index_returns_timestamp_and_named_close(stub_vendor: dict[str, int]) -> None:
    frame = vol_yf.load_vol_index("^VIX", period="1y")
    assert frame.columns == ["timestamp", "^VIX"]
    assert frame.height == 20
    assert stub_vendor["^VIX"] == 1


def test_load_vol_index_requires_a_range() -> None:
    with pytest.raises(ValueError, match="either period or start/end"):
        vol_yf.load_vol_index("^VIX")


def test_load_vol_complex_inner_join_keeps_complete_curves(stub_vendor: dict[str, int]) -> None:
    frame = vol_yf.load_vol_complex(("^VIX", "^VIX3M"), period="1y")
    assert frame.columns == ["timestamp", "^VIX", "^VIX3M"]
    assert frame.height == 10  # only the dates ^VIX3M actually has
    assert frame.null_count().sum_horizontal().item() == 0


def test_load_vol_complex_full_join_keeps_the_union(stub_vendor: dict[str, int]) -> None:
    frame = vol_yf.load_vol_complex(("^VIX", "^VIX3M"), period="1y", how="full")
    assert frame.height == 20
    assert frame["^VIX3M"].null_count() == 10


def test_load_vol_complex_is_sorted(stub_vendor: dict[str, int]) -> None:
    frame = vol_yf.load_vol_complex(("^VIX", "^VIX3M"), period="1y")
    assert frame["timestamp"].is_sorted()


def test_load_vol_complex_rejects_duplicates_and_empties() -> None:
    with pytest.raises(ValueError, match="at least one symbol"):
        vol_yf.load_vol_complex((), period="1y")
    with pytest.raises(ValueError, match="duplicate symbols"):
        vol_yf.load_vol_complex(("^VIX", "^VIX"), period="1y")


def test_default_complex_is_ascending_in_tenor() -> None:
    from qufin.volatility import VIX_TENORS

    tenors = [VIX_TENORS[s] for s in vol_yf.DEFAULT_VIX_COMPLEX]
    assert tenors == sorted(tenors)
    assert vol_yf.VOL_OF_VOL not in vol_yf.DEFAULT_VIX_COMPLEX
