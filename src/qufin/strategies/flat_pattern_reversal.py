"""
Counter-trend short at a market top, triggered by a flat correction.

Source
------
The "pauta plana" (flat-pattern) reversal from the OPLA playbook, presented as a
Forex setup on USD/JPY but described as timeframe- and instrument-agnostic
(index futures, cash equities).  The flat-correction taxonomy the entry keys off
is the one in *Sistemas de especulación*, chapter on flat patterns, classified by
the length of wave B.

The setup is deliberately rare: it opens a **short against a live uptrend**, so
every condition below is a hard gate — the original presentation is explicit that
a single failed condition voids the trade.

The six gates
-------------
C1  **Accelerating uptrend with bullish sentiment.**  Rising swing highs and
    rising swing lows, and a second, steeper trendline that forms because the
    recent pullbacks all hold above the original one.  Sentiment must read
    bullish (>= ``min_bull_sentiment``); absent a real sentiment series, a chart
    proxy stands in — see :meth:`FlatPatternReversalStrategy.scan`.

C2  **Top figure with a neckline break.**  A rally, a correction, then a second
    rally that *exceeds* the prior high, followed by a sharp turn that closes
    below the low of the valley between the two peaks.

C3  **Violent break of the accelerated trendline.**  Close pierces the steeper
    trendline by at least ``trendline_break_atr_mult`` ATRs — the multiplier is
    what encodes "violent"; set it to 0 for a plain break.

C4  **Overshoot of a relevant resistance from the left of the chart.**  A
    long-standing horizontal level, formed well before the current structure,
    that the second peak cleared by no more than ``max_overshoot_pct`` before
    turning back down.  A failed breakout, not a runaway one.

C5  **A flat correction in the last down leg.**  After the impulse down, an
    A-B-C where A is up, B down, C up, with B retracing most of A.  This is the
    "key" that says the short-term trend has flipped bearish and the down move
    most likely resumes.

C6  **Wave C dies in the moving-average zone.**  The end of wave C reaches into
    the band between the fast (20/21) and slow (50) EMA and turns down there.

Trade construction
------------------
Entry is the turn at the end of wave C, confirmed ``swing_right`` bars later when
the pivot becomes a fractal.  The stop sits just above the wave-C high — "muy
ajustado" — and the objective projects the interrupted impulse from the end of
wave C, which is what the flat predicts: the down move resumes.  A setup is only
emitted when that objective is at least ``min_rr`` times the risk; the
presentation quotes 1:3 as the minimum worth taking, with 1:8 seen in practice.
``TopStructure.measured_move`` carries the independent double-top objective for
reference; it does not gate the trade.

Causality
---------
Every gate reads bars at or before the entry bar, so ``scan`` on a full frame
never surfaces a setup that a live run could not have taken.  The converse is
not guaranteed: swing runs are collapsed to their extreme pivot, so a full-frame
scan may *drop* a setup that a live run would have fired when a later, higher
pivot supersedes the wave-C high.  The offline scan is therefore a conservative
subset of the live signal, which is the safe direction.

Quick start
-----------
    from qufin.data._types import OHLCV
    from qufin.strategies import FlatPatternReversalStrategy, FlatReversalParams

    bars: OHLCV = ...
    strat = FlatPatternReversalStrategy(FlatReversalParams(min_rr=3.0))
    for setup in strat.scan(bars):
        print(setup.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import polars as pl

from ..data._types import OHLCV
from ..indicators.moving_averages import ema
from ..indicators.support_resistance import support_resistance_from_swings
from ..indicators.volatility import atr
from ..wyckoff.swings import SwingPoint, find_swings

__all__ = [
    "FlatKind",
    "FlatPattern",
    "FlatPatternReversalStrategy",
    "FlatReversalParams",
    "ReversalSetup",
    "TopStructure",
    "Trendline",
]

FlatKind = Literal["normal", "expanded", "running"]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Trendline:
    """A straight line through two swing lows, extended forward in bar space."""

    i0: int
    p0: float
    i1: int
    p1: float

    @property
    def slope(self) -> float:
        span = self.i1 - self.i0
        if span == 0:
            return 0.0
        return (self.p1 - self.p0) / span

    def value_at(self, idx: int | np.ndarray) -> float | np.ndarray:
        return self.p0 + self.slope * (idx - self.i0)


@dataclass(slots=True, frozen=True)
class TopStructure:
    """The distribution top: two rising peaks, the valley between, and its break."""

    prior_high_idx: int
    peak_prev_idx: int
    peak_prev_price: float
    valley_idx: int
    valley_price: float
    peak_last_idx: int
    peak_last_price: float
    neckline_break_idx: int
    trendline: Trendline
    trendline_break_idx: int
    resistance_price: float
    resistance_touches: int
    overshoot_pct: float
    accelerated: bool
    sentiment: float

    @property
    def measured_move(self) -> float:
        """Classic double-top objective: valley less the height of the figure."""
        return self.valley_price - (self.peak_last_price - self.valley_price)


@dataclass(slots=True, frozen=True)
class FlatPattern:
    """An A-B-C flat correction inside a down leg — A up, B down, C up."""

    leg_high_idx: int
    leg_high_price: float
    leg_low_idx: int
    leg_low_price: float
    a_idx: int
    a_price: float
    b_idx: int
    b_price: float
    c_idx: int
    c_price: float
    b_retrace: float
    c_ratio: float
    kind: FlatKind

    @property
    def leg_height(self) -> float:
        return self.leg_high_price - self.leg_low_price

    @property
    def leg_retrace(self) -> float:
        return (self.c_price - self.leg_low_price) / self.leg_height


@dataclass(slots=True, frozen=True)
class ReversalSetup:
    """A fully-qualified short: the top that produced it and the trade levels."""

    symbol: str
    entry_idx: int
    entry_price: float
    stop_price: float
    target_price: float
    top: TopStructure
    flat: FlatPattern

    @property
    def risk(self) -> float:
        return self.stop_price - self.entry_price

    @property
    def reward(self) -> float:
        return self.entry_price - self.target_price

    @property
    def rr(self) -> float:
        return self.reward / self.risk

    def summary(self) -> str:
        return "\n".join(
            [
                f"Flat-Pattern Reversal Short — {self.symbol or 'unnamed'}",
                "=" * 44,
                f"  Entry bar      : {self.entry_idx}",
                f"  Entry / stop   : {self.entry_price:.5f} / {self.stop_price:.5f}",
                f"  Target         : {self.target_price:.5f}",
                f"  Risk : reward  : 1 : {self.rr:.2f}",
                f"  Flat kind      : {self.flat.kind} "
                f"(B {self.flat.b_retrace:.2f}A, C {self.flat.c_ratio:.2f}A)",
                f"  Top peaks      : {self.top.peak_prev_price:.5f} "
                f"-> {self.top.peak_last_price:.5f}",
                f"  Neckline break : bar {self.top.neckline_break_idx} "
                f"@ {self.top.valley_price:.5f}",
                f"  Resistance     : {self.top.resistance_price:.5f} "
                f"({self.top.resistance_touches} touches, "
                f"overshoot {self.top.overshoot_pct * 100:.2f}%)",
                f"  Sentiment      : {self.top.sentiment:.2f}",
            ]
        )


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FlatReversalParams:
    """Hyperparameters of :class:`FlatPatternReversalStrategy`.

    Defaults follow the presentation: a normal-B flat, a tight stop, and a 1:3
    minimum risk-reward.  Loosening ``allowed_flat_kinds`` or lowering
    ``min_rr`` trades fidelity for signal count.
    """

    # -- swing detection
    swing_left: int = 3
    swing_right: int = 3

    # -- C1 trend, acceleration, sentiment
    max_structure_bars: int = 250
    require_acceleration: bool = True
    accel_ratio: float = 1.2
    min_bull_sentiment: float = 0.60
    sentiment_window: int = 60
    require_gaps: bool = False
    min_up_gaps: int = 1
    gap_window: int = 60

    # -- C2 top figure
    new_high_tol: float = 0.0

    # -- C3 trendline break
    trendline_break_atr_mult: float = 0.5

    # -- C4 relevant resistance
    resistance_gap_bars: int = 60
    resistance_tolerance: float = 0.005
    min_resistance_touches: int = 2
    max_overshoot_pct: float = 0.05

    # -- C5 flat correction
    allowed_flat_kinds: tuple[FlatKind, ...] = ("normal",)
    b_retrace_min: float = 0.80
    b_expanded_threshold: float = 1.05
    c_ratio_min: float = 0.80
    c_ratio_max: float = 1.35
    max_leg_retrace: float = 0.80
    max_leg_search: int = 3

    # -- C6 moving-average zone
    ma_fast_window: int = 21
    ma_slow_window: int = 50
    ma_zone_atr_mult: float = 0.5

    # -- risk
    atr_window: int = 14
    stop_atr_mult: float = 0.10
    min_rr: float = 3.0

    # -- liquidity
    min_avg_volume: float | None = None
    volume_window: int = 20

    def __post_init__(self) -> None:
        if self.swing_left < 1 or self.swing_right < 1:
            raise ValueError("swing_left and swing_right must be >= 1")
        if self.ma_fast_window < 1 or self.ma_slow_window < 1:
            raise ValueError("moving-average windows must be >= 1")
        if self.ma_fast_window >= self.ma_slow_window:
            raise ValueError("ma_fast_window must be < ma_slow_window")
        if self.atr_window < 1:
            raise ValueError("atr_window must be >= 1")
        if self.min_rr <= 0:
            raise ValueError("min_rr must be > 0")
        if self.accel_ratio < 1.0:
            raise ValueError("accel_ratio must be >= 1")
        if not 0.0 <= self.min_bull_sentiment <= 1.0:
            raise ValueError("min_bull_sentiment must be in [0, 1]")
        if self.b_retrace_min <= 0.0:
            raise ValueError("b_retrace_min must be > 0")
        if self.c_ratio_min > self.c_ratio_max:
            raise ValueError("c_ratio_min must be <= c_ratio_max")
        if not self.allowed_flat_kinds:
            raise ValueError("allowed_flat_kinds must not be empty")
        if self.max_leg_search < 1:
            raise ValueError("max_leg_search must be >= 1")
        if self.min_avg_volume is not None and self.min_avg_volume < 0.0:
            raise ValueError("min_avg_volume must be >= 0")

    @property
    def min_bars(self) -> int:
        """Shortest frame on which a setup could possibly qualify."""
        return max(
            self.ma_slow_window + self.atr_window,
            self.sentiment_window,
            self.resistance_gap_bars,
        ) + 6 * (self.swing_left + self.swing_right + 1)


# ---------------------------------------------------------------------------
# Swing-sequence helpers
# ---------------------------------------------------------------------------


def _alternate(swings: list[SwingPoint]) -> list[SwingPoint]:
    """Collapse runs of same-kind pivots to their extreme, yielding strict H/L/H/L.

    Fractal detection can emit two highs with no low between them; structure
    analysis downstream assumes alternation, so the higher of the two wins (and
    the lower of two consecutive lows).
    """
    out: list[SwingPoint] = []
    for s in swings:
        if not out or out[-1].kind != s.kind:
            out.append(s)
            continue
        prev = out[-1]
        better = s.price > prev.price if s.kind == "H" else s.price < prev.price
        if better:
            out[-1] = s
    return out


def _classify_flat(b_retrace: float, c_price: float, a_price: float, threshold: float) -> FlatKind:
    """Name the flat by wave B's retracement of wave A, then wave C's extension.

    B retracing more than ``threshold`` of A means B overshot A's origin: the
    correction is *expanded* when C then clears A's extreme, and *running* when
    it falls short.  Anything shallower is the textbook *normal* flat.
    """
    if b_retrace <= threshold:
        return "normal"
    return "expanded" if c_price > a_price else "running"


def _first_break_below(values: np.ndarray, level: np.ndarray | float, start: int) -> int | None:
    """Index of the first bar at or after ``start`` closing below ``level``."""
    n = values.shape[0]
    if start >= n:
        return None
    seg = values[start:]
    threshold = level[start:] if isinstance(level, np.ndarray) else level
    hits = np.flatnonzero(seg < threshold)
    return int(start + hits[0]) if hits.size else None


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FlatPatternReversalStrategy:
    """Scan an OHLCV frame for flat-pattern reversal shorts.

    Parameters
    ----------
    params : FlatReversalParams, optional

    Examples
    --------
    >>> strat = FlatPatternReversalStrategy()
    >>> setups = strat.scan(bars)
    >>> frame = strat.signal_frame(bars)
    """

    params: FlatReversalParams = field(default_factory=FlatReversalParams)

    # ------------------------------------------------------------------ public

    def scan(self, bars: OHLCV, *, sentiment: float | None = None) -> list[ReversalSetup]:
        """Return every qualifying short setup, in entry-bar order.

        Parameters
        ----------
        bars
            The context frame.  Structure (C1-C4) and the entry trigger (C5-C6)
            are read from the same frame; run it on the entry timeframe and pass
            a ``max_structure_bars`` wide enough to hold the higher-timeframe
            top if you want the original two-timeframe treatment.
        sentiment
            Bullish share in [0, 1] — e.g. 0.7 for a 70%-bullish survey.  When
            omitted, a chart proxy is used in its place: the fraction of the last
            ``sentiment_window`` bars closing above the fast EMA, measured at the
            second peak.  This is a stand-in for a real positioning read, not an
            equivalent of one.
        """
        p = self.params
        n = bars.n_bars
        if n < p.min_bars:
            return []
        if sentiment is not None and not 0.0 <= sentiment <= 1.0:
            raise ValueError(f"sentiment must be in [0, 1], got {sentiment}")

        high = bars.high()
        low = bars.low()
        close = bars.close()
        volume = bars.volume()

        atr_vals = np.nan_to_num(atr(high, low, close, window=p.atr_window), nan=0.0)
        ma_fast = ema(close, p.ma_fast_window)
        ma_slow = ema(close, p.ma_slow_window)

        raw = find_swings(bars, left=p.swing_left, right=p.swing_right)
        swings = _alternate(raw)
        if len(swings) < 9:
            return []

        setups: list[ReversalSetup] = []
        seen_entries: set[int] = set()
        for k in range(4, len(swings)):
            if swings[k].kind != "H":
                continue
            top = self._qualify_top(swings, k, close, high, low, atr_vals, n, sentiment)
            if top is None:
                continue
            setup = self._qualify_entry(
                swings, k, top, bars.symbol, high, close, volume, atr_vals, ma_fast, ma_slow, n
            )
            if setup is None or setup.entry_idx in seen_entries:
                continue
            seen_entries.add(setup.entry_idx)
            setups.append(setup)

        setups.sort(key=lambda s: s.entry_idx)
        return setups

    def signal_frame(self, bars: OHLCV, *, sentiment: float | None = None) -> pl.DataFrame:
        """Per-bar view of :meth:`scan`, aligned 1:1 with the input frame.

        Columns: ``timestamp``, ``short_entry``, ``entry_price``, ``stop_price``,
        ``target_price``, ``rr``, ``flat_kind``.  Non-entry bars carry nulls.
        """
        n = bars.n_bars
        short_entry = np.zeros(n, dtype=bool)
        entry_price = np.full(n, np.nan, dtype=np.float64)
        stop_price = np.full(n, np.nan, dtype=np.float64)
        target_price = np.full(n, np.nan, dtype=np.float64)
        rr = np.full(n, np.nan, dtype=np.float64)
        flat_kind: list[str | None] = [None] * n

        for s in self.scan(bars, sentiment=sentiment):
            i = s.entry_idx
            short_entry[i] = True
            entry_price[i] = s.entry_price
            stop_price[i] = s.stop_price
            target_price[i] = s.target_price
            rr[i] = s.rr
            flat_kind[i] = s.flat.kind

        return pl.DataFrame(
            {
                "timestamp": bars.data["timestamp"],
                "short_entry": short_entry,
                "entry_price": entry_price,
                "stop_price": stop_price,
                "target_price": target_price,
                "rr": rr,
                "flat_kind": pl.Series(flat_kind, dtype=pl.Utf8),
            }
        )

    # ------------------------------------------------------- C1-C4: the top

    def _qualify_top(
        self,
        swings: list[SwingPoint],
        k: int,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        atr_vals: np.ndarray,
        n: int,
        sentiment: float | None,
    ) -> TopStructure | None:
        """Check C1-C4 on the top anchored at swing high ``swings[k]``."""
        p = self.params
        peak_last = swings[k]
        valley = swings[k - 1]
        peak_prev = swings[k - 2]
        low_prev = swings[k - 3]
        prior_high = swings[k - 4]

        if peak_last.idx - prior_high.idx > p.max_structure_bars:
            return None

        # C2 — second peak clears the first; C1 — the structure below it rises.
        if peak_last.price <= peak_prev.price * (1.0 + p.new_high_tol):
            return None
        if peak_prev.price <= prior_high.price or valley.price <= low_prev.price:
            return None

        trendline = Trendline(i0=low_prev.idx, p0=low_prev.price, i1=valley.idx, p1=valley.price)
        if trendline.slope <= 0.0:
            return None

        accelerated = self._is_accelerating(swings, k, trendline)
        if p.require_acceleration and not accelerated:
            return None

        sentiment_score = (
            sentiment if sentiment is not None else self._chart_sentiment(close, peak_last.idx)
        )
        if sentiment_score < p.min_bull_sentiment:
            return None
        if p.require_gaps and self._count_up_gaps(high, low, peak_last.idx) < p.min_up_gaps:
            return None

        # C2 — the turn closes below the valley between the peaks.
        neckline_idx = _first_break_below(
            close, valley.price, max(peak_last.idx + p.swing_right, valley.idx + 1)
        )
        if neckline_idx is None:
            return None

        # C3 — and pierces the accelerated trendline by a full ATR fraction.
        tl_start = max(valley.idx + p.swing_right, peak_last.idx)
        idxs = np.arange(tl_start, n, dtype=np.float64)
        line_vals = np.asarray(trendline.value_at(idxs), dtype=np.float64)
        threshold = np.full(n, np.inf, dtype=np.float64)
        threshold[tl_start:] = line_vals - p.trendline_break_atr_mult * atr_vals[tl_start:]
        trendline_idx = _first_break_below(close, threshold, tl_start)
        if trendline_idx is None:
            return None

        # C4 — the second peak overshot a long-standing level from the left.
        resistance = self._relevant_resistance(swings, peak_prev.idx, peak_last.price)
        if resistance is None:
            return None
        res_price, res_touches = resistance
        overshoot = (peak_last.price - res_price) / res_price

        return TopStructure(
            prior_high_idx=prior_high.idx,
            peak_prev_idx=peak_prev.idx,
            peak_prev_price=peak_prev.price,
            valley_idx=valley.idx,
            valley_price=valley.price,
            peak_last_idx=peak_last.idx,
            peak_last_price=peak_last.price,
            neckline_break_idx=neckline_idx,
            trendline=trendline,
            trendline_break_idx=trendline_idx,
            resistance_price=res_price,
            resistance_touches=res_touches,
            overshoot_pct=overshoot,
            accelerated=accelerated,
            sentiment=sentiment_score,
        )

    def _is_accelerating(self, swings: list[SwingPoint], k: int, recent: Trendline) -> bool:
        """Is the recent trendline materially steeper than the original one?

        The original line joins the two earliest lows of the structure; the trend
        accelerates when the later lows sit above it *and* the line they define
        is at least ``accel_ratio`` times as steep.
        """
        p = self.params
        if k < 5:
            return False
        first_low = swings[k - 5]
        low_prev = swings[k - 3]
        origin = Trendline(i0=first_low.idx, p0=first_low.price, i1=low_prev.idx, p1=low_prev.price)
        if origin.slope <= 0.0:
            return False
        if recent.slope < p.accel_ratio * origin.slope:
            return False
        return recent.p1 > float(origin.value_at(recent.i1))

    def _chart_sentiment(self, close: np.ndarray, idx: int) -> float:
        """Proxy for bullish sentiment: share of recent closes above the fast EMA."""
        p = self.params
        start = max(0, idx - p.sentiment_window + 1)
        window_close = close[start : idx + 1]
        window_ma = ema(close, p.ma_fast_window)[start : idx + 1]
        valid = ~np.isnan(window_ma)
        if not valid.any():
            return 0.0
        return float(np.mean(window_close[valid] > window_ma[valid]))

    def _count_up_gaps(self, high: np.ndarray, low: np.ndarray, idx: int) -> int:
        """Bars opening their whole range above the prior bar's high."""
        p = self.params
        start = max(1, idx - p.gap_window + 1)
        if start > idx:
            return 0
        return int(np.count_nonzero(low[start : idx + 1] > high[start - 1 : idx]))

    def _relevant_resistance(
        self, swings: list[SwingPoint], peak_prev_idx: int, peak_price: float
    ) -> tuple[float, int] | None:
        """Nearest clustered resistance below the top, formed well to its left."""
        p = self.params
        cutoff = peak_prev_idx - p.resistance_gap_bars
        left = [s for s in swings if s.idx <= cutoff]
        if not left:
            return None
        levels = support_resistance_from_swings(left, tolerance=p.resistance_tolerance)
        best: tuple[float, int] | None = None
        for level in levels:
            if level.kind not in ("R", "SR"):
                continue
            if level.touches < p.min_resistance_touches or level.price > peak_price:
                continue
            if best is None or level.price > best[0]:
                best = (level.price, level.touches)
        if best is None:
            return None
        if (peak_price - best[0]) / best[0] > p.max_overshoot_pct:
            return None
        return best

    # ---------------------------------------------------- C5-C6: the trigger

    def _qualify_entry(
        self,
        swings: list[SwingPoint],
        k: int,
        top: TopStructure,
        symbol: str,
        high: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
        atr_vals: np.ndarray,
        ma_fast: np.ndarray,
        ma_slow: np.ndarray,
        n: int,
    ) -> ReversalSetup | None:
        """Find the flat correction after the top and price the resulting short."""
        p = self.params
        for step in range(p.max_leg_search):
            j = k + 2 * step
            if j + 4 >= len(swings):
                return None
            flat = self._build_flat(swings, j, top)
            if flat is None:
                continue
            if top.trendline_break_idx > flat.c_idx:
                continue
            if not self._in_ma_zone(flat, ma_fast, ma_slow, atr_vals):
                continue
            setup = self._price_trade(flat, top, symbol, high, close, volume, atr_vals, n)
            if setup is not None:
                return setup
        return None

    def _build_flat(
        self, swings: list[SwingPoint], j: int, top: TopStructure
    ) -> FlatPattern | None:
        """Validate ``swings[j:j+5]`` as leg-high, leg-low, A, B, C of a flat."""
        p = self.params
        leg_high, leg_low, wave_a, wave_b, wave_c = swings[j : j + 5]
        if leg_high.kind != "H":
            return None
        if leg_high.price > top.peak_last_price:
            return None
        # The impulse leg must be the one that broke the neckline.
        if leg_low.idx < top.neckline_break_idx:
            return None

        leg_height = leg_high.price - leg_low.price
        a_height = wave_a.price - leg_low.price
        if leg_height <= 0.0 or a_height <= 0.0:
            return None

        b_retrace = (wave_a.price - wave_b.price) / a_height
        c_ratio = (wave_c.price - wave_b.price) / a_height
        if b_retrace < p.b_retrace_min:
            return None
        if not p.c_ratio_min <= c_ratio <= p.c_ratio_max:
            return None

        kind = _classify_flat(b_retrace, wave_c.price, wave_a.price, p.b_expanded_threshold)
        if kind not in p.allowed_flat_kinds:
            return None

        # A correction that undoes its own leg is a reversal, not a pause.
        if wave_c.price >= leg_high.price:
            return None
        if (wave_c.price - leg_low.price) / leg_height > p.max_leg_retrace:
            return None

        return FlatPattern(
            leg_high_idx=leg_high.idx,
            leg_high_price=leg_high.price,
            leg_low_idx=leg_low.idx,
            leg_low_price=leg_low.price,
            a_idx=wave_a.idx,
            a_price=wave_a.price,
            b_idx=wave_b.idx,
            b_price=wave_b.price,
            c_idx=wave_c.idx,
            c_price=wave_c.price,
            b_retrace=b_retrace,
            c_ratio=c_ratio,
            kind=kind,
        )

    def _in_ma_zone(
        self,
        flat: FlatPattern,
        ma_fast: np.ndarray,
        ma_slow: np.ndarray,
        atr_vals: np.ndarray,
    ) -> bool:
        """Did wave C reach into the fast/slow moving-average band and stall there?"""
        p = self.params
        i = flat.c_idx
        f = float(ma_fast[i])
        s = float(ma_slow[i])
        if not (np.isfinite(f) and np.isfinite(s)):
            return False
        band_low = min(f, s)
        band_high = max(f, s)
        tol = p.ma_zone_atr_mult * float(atr_vals[i])
        return band_low - tol <= flat.c_price <= band_high + tol

    def _price_trade(
        self,
        flat: FlatPattern,
        top: TopStructure,
        symbol: str,
        high: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
        atr_vals: np.ndarray,
        n: int,
    ) -> ReversalSetup | None:
        """Turn a qualified flat into entry/stop/target, or reject on risk-reward."""
        p = self.params
        entry_idx = flat.c_idx + p.swing_right
        if entry_idx >= n:
            return None
        # Wave C must still stand as the extreme, and price must have turned down.
        if float(np.max(high[flat.c_idx + 1 : entry_idx + 1])) > flat.c_price:
            return None
        if close[entry_idx] >= close[flat.c_idx]:
            return None

        if p.min_avg_volume is not None:
            start = max(0, entry_idx - p.volume_window + 1)
            if float(np.mean(volume[start : entry_idx + 1])) < p.min_avg_volume:
                return None

        entry_price = float(close[entry_idx])
        swing_high = float(np.max(high[flat.b_idx : entry_idx + 1]))
        stop_price = swing_high + p.stop_atr_mult * float(atr_vals[entry_idx])
        risk = stop_price - entry_price
        if risk <= 0.0:
            return None

        # The flat says the interrupted impulse resumes, so project it from the
        # end of wave C. ``top.measured_move`` is the independent double-top
        # objective, kept for reference rather than used to size the trade.
        target_price = flat.c_price - flat.leg_height
        if (entry_price - target_price) / risk < p.min_rr:
            return None

        return ReversalSetup(
            symbol=symbol,
            entry_idx=entry_idx,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            top=top,
            flat=flat,
        )
