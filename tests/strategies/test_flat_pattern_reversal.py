"""Flat-pattern reversal: figure detection, every gate, causality, trade levels."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from qufin.data._types import OHLCV
from qufin.strategies import (
    FlatPatternReversalStrategy,
    FlatReversalParams,
)
from qufin.strategies.flat_pattern_reversal import _alternate, _classify_flat
from qufin.wyckoff.swings import SwingPoint

# The textbook figure, laid out as (bar index, close) anchors and interpolated
# linearly between them so every pivot lands exactly on an anchor:
#
#   bars   0- 60  two touches of a 100.0 resistance, then a long decline
#   bars  60-150  base well below it (creates the left-of-chart gap)
#   bars 150-211  uptrend: rising lows 88 -> 91 -> 95.5, accelerating
#   bars 198-226  top figure: peak 99, valley 95.5, peak 101 (clears resistance)
#   bars 226-258  impulse down to 92, then the A-B-C flat: 94.4 / 92.3 / 94.5
#   bars 258+     the resumed down leg
_ANCHORS: list[tuple[int, float]] = [
    (0, 86.0),
    (15, 100.0),
    (30, 90.0),
    (45, 100.15),
    (60, 84.0),
    (80, 88.0),
    (105, 82.0),
    (125, 92.0),
    (150, 88.0),
    (165, 93.0),
    (180, 91.0),
    (198, 99.0),
    (211, 95.5),
    (226, 101.0),
    (234, 92.0),
    (242, 94.4),
    (250, 92.3),
    (258, 94.5),
    (278, 88.0),
    (318, 85.0),
    (358, 84.0),
]

_PEAK_LAST_IDX = 226
_C_IDX = 258
_ENTRY_IDX = 261  # _C_IDX + swing_right


def _build(anchors: list[tuple[int, float]] | None = None, *, delta: float = 0.35) -> OHLCV:
    """Piecewise-linear closes with a constant intrabar range of ``delta``."""
    pts = anchors if anchors is not None else _ANCHORS
    n = pts[-1][0] + 1
    close = np.empty(n, dtype=np.float64)
    for (i0, p0), (i1, p1) in zip(pts, pts[1:], strict=False):
        close[i0 : i1 + 1] = np.linspace(p0, p1, i1 - i0 + 1)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(n)],
            "open": np.concatenate([[close[0]], close[:-1]]),
            "high": close + delta,
            "low": close - delta,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        }
    )
    return OHLCV.from_records(frame, symbol="TEST")


def _replace(anchors: list[tuple[int, float]], idx: int, price: float) -> list[tuple[int, float]]:
    return [(i, price if i == idx else p) for i, p in anchors]


@pytest.fixture
def bars() -> OHLCV:
    return _build()


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------


def test_detects_the_textbook_figure(bars: OHLCV) -> None:
    setups = FlatPatternReversalStrategy().scan(bars)
    assert len(setups) == 1
    s = setups[0]
    assert s.entry_idx == _ENTRY_IDX
    assert s.symbol == "TEST"
    assert s.top.peak_last_idx == _PEAK_LAST_IDX
    assert s.flat.c_idx == _C_IDX
    assert s.flat.kind == "normal"
    assert "Flat-Pattern Reversal Short" in s.summary()


def test_top_structure_matches_the_chart(bars: OHLCV) -> None:
    top = FlatPatternReversalStrategy().scan(bars)[0].top
    assert top.peak_last_price > top.peak_prev_price  # second peak clears the first
    assert top.valley_price < top.peak_prev_price
    assert top.neckline_break_idx > top.peak_last_idx
    assert top.trendline_break_idx > top.peak_last_idx
    assert top.trendline.slope > 0.0
    assert top.accelerated
    assert top.resistance_touches >= 2
    assert 0.0 <= top.overshoot_pct <= 0.05
    assert top.sentiment >= 0.60


def test_flat_waves_are_a_normal_flat(bars: OHLCV) -> None:
    flat = FlatPatternReversalStrategy().scan(bars)[0].flat
    assert flat.leg_low_idx < flat.a_idx < flat.b_idx < flat.c_idx
    assert flat.a_price > flat.leg_low_price  # A up
    assert flat.b_price < flat.a_price  # B down
    assert flat.c_price > flat.b_price  # C up
    assert 0.80 <= flat.b_retrace <= 1.05
    assert flat.c_price < flat.leg_high_price
    assert flat.leg_retrace < 0.80


def test_trade_levels_are_coherent(bars: OHLCV) -> None:
    s = FlatPatternReversalStrategy().scan(bars)[0]
    assert s.stop_price > s.entry_price, "a short's stop sits above entry"
    assert s.target_price < s.entry_price
    assert s.stop_price > s.flat.c_price, "stop must clear the wave-C high"
    assert s.risk > 0.0 and s.reward > 0.0
    assert s.rr >= 3.0
    assert s.rr == pytest.approx(s.reward / s.risk)


def test_entry_lands_after_the_wave_c_pivot_is_confirmed(bars: OHLCV) -> None:
    p = FlatReversalParams()
    s = FlatPatternReversalStrategy(p).scan(bars)[0]
    assert s.entry_idx == s.flat.c_idx + p.swing_right
    close = bars.close()
    assert close[s.entry_idx] < close[s.flat.c_idx], "entry only after the turn down"


# ---------------------------------------------------------------------------
# Causality
# ---------------------------------------------------------------------------


def test_setup_survives_truncation_at_its_entry_bar(bars: OHLCV) -> None:
    """The decisive look-ahead check.

    Every gate must be computable from bars up to and including the entry bar.
    Truncating the frame there and re-scanning has to yield the same setup with
    the same levels — if any gate peeked ahead, the setup would vanish or move.
    """
    full = FlatPatternReversalStrategy().scan(bars)[0]
    truncated = bars.slice_bars(0, full.entry_idx + 1)
    again = FlatPatternReversalStrategy().scan(truncated)
    assert len(again) == 1
    assert again[0].entry_idx == full.entry_idx
    assert again[0].entry_price == pytest.approx(full.entry_price)
    assert again[0].stop_price == pytest.approx(full.stop_price)
    assert again[0].target_price == pytest.approx(full.target_price)


def test_no_setup_before_the_entry_bar(bars: OHLCV) -> None:
    """Truncating one bar early must produce nothing — the turn isn't confirmed."""
    early = bars.slice_bars(0, _ENTRY_IDX)
    assert FlatPatternReversalStrategy().scan(early) == []


# ---------------------------------------------------------------------------
# Each gate, removed in turn
# ---------------------------------------------------------------------------


def test_no_signal_without_a_top_figure() -> None:
    """A second peak that fails to clear the first is not the figure."""
    anchors = _replace(_ANCHORS, 226, 98.0)  # below the 99.0 first peak
    assert FlatPatternReversalStrategy().scan(_build(anchors)) == []


def test_no_signal_when_the_neckline_holds() -> None:
    """Without a close below the valley between the peaks there is no break."""
    anchors = _replace(_ANCHORS, 234, 95.6)  # decline stops above the 95.5 valley
    assert FlatPatternReversalStrategy().scan(_build(anchors)) == []


def test_no_signal_when_resistance_is_overshot_too_far() -> None:
    """Clearing the level by miles is a breakout, not the failed one we short."""
    anchors = _replace(_ANCHORS, 226, 112.0)  # ~12% above the 100.1 resistance
    assert FlatPatternReversalStrategy().scan(_build(anchors)) == []


def test_no_signal_without_a_relevant_resistance(bars: OHLCV) -> None:
    """Demanding more touches than the chart offers voids the setup."""
    params = FlatReversalParams(min_resistance_touches=5)
    assert FlatPatternReversalStrategy(params).scan(bars) == []


def test_no_signal_when_sentiment_is_not_bullish(bars: OHLCV) -> None:
    """The trade is only taken against a genuinely bullish crowd."""
    strat = FlatPatternReversalStrategy()
    assert strat.scan(bars, sentiment=0.75) != []
    assert strat.scan(bars, sentiment=0.40) == []


def test_no_signal_when_the_trend_is_not_accelerating() -> None:
    """Flatten the early trendline's successor so no second, steeper line forms."""
    params = FlatReversalParams(accel_ratio=6.0)
    assert FlatPatternReversalStrategy(params).scan(_build()) == []


def test_acceleration_gate_can_be_switched_off(bars: OHLCV) -> None:
    params = FlatReversalParams(accel_ratio=6.0, require_acceleration=False)
    setups = FlatPatternReversalStrategy(params).scan(bars)
    assert len(setups) == 1
    assert not setups[0].top.accelerated


def test_no_signal_when_the_correction_is_not_a_flat() -> None:
    """A shallow B makes it a zigzag; the flat is the key to the entry."""
    anchors = _replace(_ANCHORS, 250, 93.9)  # B barely retraces A
    assert FlatPatternReversalStrategy().scan(_build(anchors)) == []


def test_flat_kind_filter_excludes_the_normal_flat(bars: OHLCV) -> None:
    params = FlatReversalParams(allowed_flat_kinds=("expanded",))
    assert FlatPatternReversalStrategy(params).scan(bars) == []


def test_no_signal_when_wave_c_misses_the_moving_average_zone(bars: OHLCV) -> None:
    """Wave C has to die in the 21/50 band — that is where the turn is taken."""
    params = FlatReversalParams(ma_zone_atr_mult=0.0, ma_fast_window=3, ma_slow_window=5)
    assert FlatPatternReversalStrategy(params).scan(bars) == []


def test_no_signal_when_risk_reward_is_insufficient(bars: OHLCV) -> None:
    strat = FlatPatternReversalStrategy(FlatReversalParams(min_rr=3.0))
    assert strat.scan(bars)[0].rr < 50.0
    assert FlatPatternReversalStrategy(FlatReversalParams(min_rr=50.0)).scan(bars) == []


def test_no_signal_when_the_market_is_too_thin(bars: OHLCV) -> None:
    """The pattern is only traded in liquid markets."""
    params = FlatReversalParams(min_avg_volume=5_000_000.0)
    assert FlatPatternReversalStrategy(params).scan(bars) == []
    assert FlatPatternReversalStrategy(FlatReversalParams(min_avg_volume=1.0)).scan(bars) != []


def test_gap_requirement_is_opt_in(bars: OHLCV) -> None:
    """The synthetic frame is continuous, so demanding gaps voids the setup."""
    assert FlatPatternReversalStrategy().scan(bars) != []
    params = FlatReversalParams(require_gaps=True, min_up_gaps=1)
    assert FlatPatternReversalStrategy(params).scan(bars) == []


# ---------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------


def test_no_signal_in_a_plain_uptrend() -> None:
    rng = np.random.default_rng(7)
    n = 600
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.004, size=n)))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(n)],
            "open": np.concatenate([[close[0]], close[:-1]]),
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": np.full(n, 1_000.0),
        }
    )
    assert FlatPatternReversalStrategy().scan(OHLCV.from_records(frame)) == []


def test_short_frame_returns_nothing() -> None:
    assert FlatPatternReversalStrategy().scan(_build().slice_bars(0, 40)) == []


def test_scan_rejects_out_of_range_sentiment(bars: OHLCV) -> None:
    with pytest.raises(ValueError):
        FlatPatternReversalStrategy().scan(bars, sentiment=1.4)


# ---------------------------------------------------------------------------
# Signal frame
# ---------------------------------------------------------------------------


def test_signal_frame_aligns_with_the_input(bars: OHLCV) -> None:
    frame = FlatPatternReversalStrategy().signal_frame(bars)
    assert frame.height == bars.n_bars
    assert set(frame.columns) == {
        "timestamp",
        "short_entry",
        "entry_price",
        "stop_price",
        "target_price",
        "rr",
        "flat_kind",
    }
    entries = frame.with_row_index("i").filter(pl.col("short_entry"))
    assert entries.height == 1
    assert int(entries["i"][0]) == _ENTRY_IDX
    assert entries["flat_kind"][0] == "normal"
    assert frame["entry_price"].null_count() == 0  # NaN, not null
    assert np.isnan(frame["stop_price"][0])


# ---------------------------------------------------------------------------
# Helpers and parameter validation
# ---------------------------------------------------------------------------


def _swing(idx: int, price: float, kind: str) -> SwingPoint:
    return SwingPoint(
        idx=idx,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=idx),
        price=price,
        kind=kind,  # type: ignore[arg-type]
        strength=3,
    )


def test_alternate_keeps_the_extreme_of_each_run() -> None:
    raw = [
        _swing(0, 10.0, "H"),
        _swing(5, 12.0, "H"),  # higher high in the same run — wins
        _swing(10, 8.0, "L"),
        _swing(15, 6.0, "L"),  # lower low in the same run — wins
        _swing(20, 11.0, "H"),
    ]
    out = _alternate(raw)
    assert [(s.idx, s.price, s.kind) for s in out] == [
        (5, 12.0, "H"),
        (15, 6.0, "L"),
        (20, 11.0, "H"),
    ]


def test_alternate_is_a_noop_on_alternating_input() -> None:
    raw = [_swing(0, 10.0, "H"), _swing(5, 8.0, "L"), _swing(10, 11.0, "H")]
    assert _alternate(raw) == raw


def test_alternate_handles_empty_input() -> None:
    assert _alternate([]) == []


@pytest.mark.parametrize(
    ("b_retrace", "c_price", "a_price", "expected"),
    [
        (0.95, 10.0, 10.2, "normal"),  # B stays inside A
        (1.20, 10.5, 10.0, "expanded"),  # B overshoots, C clears A
        (1.20, 9.5, 10.0, "running"),  # B overshoots, C falls short
    ],
)
def test_classify_flat(b_retrace: float, c_price: float, a_price: float, expected: str) -> None:
    assert _classify_flat(b_retrace, c_price, a_price, 1.05) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"swing_left": 0},
        {"swing_right": 0},
        {"ma_fast_window": 50, "ma_slow_window": 21},
        {"atr_window": 0},
        {"min_rr": 0.0},
        {"accel_ratio": 0.5},
        {"min_bull_sentiment": 1.5},
        {"b_retrace_min": 0.0},
        {"c_ratio_min": 2.0, "c_ratio_max": 1.0},
        {"allowed_flat_kinds": ()},
        {"max_leg_search": 0},
        {"min_avg_volume": -1.0},
    ],
)
def test_params_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        FlatReversalParams(**kwargs)  # type: ignore[arg-type]


def test_default_params_are_the_presentation_defaults() -> None:
    p = FlatReversalParams()
    assert p.allowed_flat_kinds == ("normal",)
    assert p.min_rr == 3.0
    assert (p.ma_fast_window, p.ma_slow_window) == (21, 50)
    assert p.min_bull_sentiment == 0.60
    assert p.min_bars > 0
