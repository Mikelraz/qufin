"""FlatPatternReversalAdapter driven by the backtest engine end to end."""

from __future__ import annotations

import polars as pl
import pytest

from qufin.strategies import FlatReversalParams
from qufin.trading import BacktestEngine
from qufin.trading.engine.clock import Clock
from qufin.trading.strategy import FlatPatternReversalAdapter
from tests.strategies.test_flat_pattern_reversal import _ANCHORS, _ENTRY_IDX, _build, _replace

_SYMBOL = "TEST"


def _frames(anchors: list[tuple[int, float]] | None = None) -> dict[str, pl.DataFrame]:
    return {_SYMBOL: _build(anchors).data}


def _run(adapter: FlatPatternReversalAdapter, anchors: list[tuple[int, float]] | None = None):
    engine = BacktestEngine(strategy=adapter, clock=Clock(bars=_frames(anchors)))
    return engine.run()


@pytest.fixture
def adapter() -> FlatPatternReversalAdapter:
    return FlatPatternReversalAdapter(symbol=_SYMBOL, lookback_bars=400)


def test_adapter_opens_a_short_at_the_setup(adapter: FlatPatternReversalAdapter) -> None:
    report = _run(adapter)
    trades = report.trades
    assert trades.height >= 1
    first = trades.row(0, named=True)
    assert first["qty"] < 0.0, "the pattern is short-only"


def test_short_is_opened_on_the_bar_after_the_entry_signal(
    adapter: FlatPatternReversalAdapter,
) -> None:
    """The signal fires at the entry bar; the engine fills it at the next open."""
    report = _run(adapter)
    entry_ts = _build().data["timestamp"][_ENTRY_IDX + 1]
    assert report.trades.row(0, named=True)["timestamp"] == entry_ts


def test_position_is_closed_again(adapter: FlatPatternReversalAdapter) -> None:
    """The stop / target logic must flatten the book rather than hold forever."""
    report = _run(adapter)
    qty = report.trades["qty"].to_list()
    assert len(qty) >= 2
    assert sum(qty) == pytest.approx(0.0, abs=1e-6)


def test_short_exits_at_the_target_on_the_resumed_leg(
    adapter: FlatPatternReversalAdapter,
) -> None:
    """The default path keeps falling, so the objective is reached."""
    report = _run(adapter)
    qty = report.trades["qty"].to_list()
    prices = report.trades["price"].to_list()
    assert qty[0] < 0.0 and qty[1] > 0.0, "short opened, then covered"
    assert prices[1] < prices[0], "a profitable short covers below its entry"
    assert adapter._stop is None and adapter._target is None


def test_stop_exit_when_price_rallies_through_the_wave_c_high() -> None:
    """Rally straight after the entry and the tight stop must take the loss.

    Wave C still has to form, so price dips for four bars (confirming the pivot
    and firing the entry at bar 261) before turning back up through the stop.
    """
    anchors = [(i, p) for i, p in _ANCHORS if i <= 258]
    anchors += [(262, 93.3), (282, 101.0), (318, 104.0), (358, 106.0)]
    adapter = FlatPatternReversalAdapter(symbol=_SYMBOL, lookback_bars=400)
    report = _run(adapter, anchors)
    qty = report.trades["qty"].to_list()
    prices = report.trades["price"].to_list()
    assert len(qty) >= 2
    assert qty[0] < 0.0 and qty[1] > 0.0
    assert prices[1] > prices[0], "a stopped-out short covers above its entry"


def test_no_trades_when_the_figure_is_absent() -> None:
    """Break the top figure and the adapter must stay flat all run."""
    anchors = _replace(_ANCHORS, 226, 98.0)
    adapter = FlatPatternReversalAdapter(symbol=_SYMBOL, lookback_bars=400)
    report = _run(adapter, anchors)
    assert report.trades.height == 0


def test_adapter_is_flat_before_the_setup(adapter: FlatPatternReversalAdapter) -> None:
    report = _run(adapter)
    first_ts = report.trades.row(0, named=True)["timestamp"]
    setup_ts = _build().data["timestamp"][_ENTRY_IDX]
    assert first_ts > setup_ts, "nothing may trade before the entry bar closes"


def test_weight_is_validated() -> None:
    with pytest.raises(ValueError):
        FlatPatternReversalAdapter(symbol=_SYMBOL, weight=0.0)
    with pytest.raises(ValueError):
        FlatPatternReversalAdapter(symbol=_SYMBOL, weight=1.5)


def test_lookback_must_cover_the_scanner_minimum() -> None:
    params = FlatReversalParams()
    with pytest.raises(ValueError, match="below the scanner's minimum"):
        FlatPatternReversalAdapter(symbol=_SYMBOL, params=params, lookback_bars=params.min_bars - 1)


def test_missing_symbol_history_is_a_no_op() -> None:
    adapter = FlatPatternReversalAdapter(symbol="ABSENT", lookback_bars=400)
    report = _run(adapter)
    assert report.trades.height == 0
