"""
Adapters that wrap existing ``qufin.strategies`` models in the
``Strategy`` protocol so they run on the new engine.

``MeanReversionAdapter`` is the minimal worked example — the wrapped model's
online ``step(price)`` API makes it trivial. ``FlatPatternReversalAdapter``
covers the other shape: a pattern scanner that needs a window of history per
bar and carries its own stop/target state. The remaining strategies
(``GARCHVolTargetStrategy``, ``CointegrationPairsStrategy``,
``RegimeSwitchingStrategy``) follow the first template: instantiate, reset
on ``on_start``, call the model's per-bar update inside ``on_bar``, and
translate its output into a ``Signal`` with ``SignalKind.TARGET_WEIGHT``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from ...data._types import OHLCV
from ...strategies.flat_pattern_reversal import (
    FlatPatternReversalStrategy,
    FlatReversalParams,
)
from ...strategies.mean_reversion import MeanReversionStrategy, StrategyParams
from .._types import Fill, Order, Signal, SignalKind
from .base import StrategyBase, StrategyContext

_OHLCV_COLS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")


@dataclass
class MeanReversionAdapter(StrategyBase):
    """Run ``qufin.strategies.MeanReversionStrategy`` on the new engine.

    The wrapped model's online ``step(price)`` is fed the latest close at
    every bar and its ``signal`` field becomes a target weight in
    {-1, 0, +1}.
    """

    symbol: str
    params: StrategyParams
    _model: MeanReversionStrategy | None = field(default=None, init=False, repr=False)

    def on_start(self, ctx: StrategyContext) -> None:
        del ctx
        self._model = MeanReversionStrategy(params=self.params)
        self._model.reset()

    def on_bar(self, ctx: StrategyContext) -> list[Order | Signal]:
        frame = ctx.history.get(self.symbol)
        if frame is None or frame.height == 0 or self._model is None:
            return []
        latest_close = float(frame["close"][-1])
        state = self._model.step(latest_close)
        signal = float(state["signal"])
        return [Signal(asset=self.symbol, kind=SignalKind.TARGET_WEIGHT, value=signal)]

    def on_fill(self, fill: Fill, ctx: StrategyContext) -> None:
        del fill, ctx


@dataclass
class FlatPatternReversalAdapter(StrategyBase):
    """Run ``qufin.strategies.FlatPatternReversalStrategy`` on the engine.

    Shorts are opened at ``-weight`` when a setup's entry bar is the bar just
    closed, and closed when the *completed* bar traded through the stop or the
    target.  Both exits are evaluated on bar ``t`` and executed at ``t+1``, so
    the engine's look-ahead invariant holds; a real intrabar stop fill will beat
    the backtest's next-open fill, which makes reported results conservative on
    winners and optimistic on losers.  Route ``setup.stop_price`` as a real
    ``OrderType.STOP`` order when trading live.

    ``lookback_bars`` bounds the per-bar scan cost.  A scan is superlinear in
    its window (each candidate top re-clusters the left-of-chart levels), so
    capping the window is what keeps a run linear in bar count: at the default
    1000 the scan costs ~3 ms, i.e. roughly 3 s per 1000 bars backtested.  The
    cap must still comfortably exceed ``params.max_structure_bars`` plus
    ``params.resistance_gap_bars`` or the resistance gate can never pass.
    Scanning is skipped entirely while a position is open.
    """

    symbol: str
    params: FlatReversalParams = field(default_factory=FlatReversalParams)
    weight: float = 1.0
    lookback_bars: int = 1000
    sentiment: float | None = None
    _scanner: FlatPatternReversalStrategy | None = field(default=None, init=False, repr=False)
    _stop: float | None = field(default=None, init=False, repr=False)
    _target: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.weight <= 1.0:
            raise ValueError(f"weight must be in (0, 1], got {self.weight}")
        if self.lookback_bars < self.params.min_bars:
            raise ValueError(
                f"lookback_bars ({self.lookback_bars}) is below the scanner's minimum "
                f"frame length ({self.params.min_bars})"
            )

    def on_start(self, ctx: StrategyContext) -> None:
        del ctx
        self._scanner = FlatPatternReversalStrategy(params=self.params)
        self._stop = None
        self._target = None

    def on_bar(self, ctx: StrategyContext) -> list[Order | Signal]:
        frame = ctx.history.get(self.symbol)
        if frame is None or frame.height == 0 or self._scanner is None:
            return []

        if self._is_short(ctx):
            return self._maybe_exit(frame)

        if frame.height < self.params.min_bars:
            return []
        window = frame.tail(self.lookback_bars)
        bars = OHLCV.from_records(
            window.select([c for c in _OHLCV_COLS if c in window.columns]),
            symbol=self.symbol,
        )
        last_idx = bars.n_bars - 1
        for setup in self._scanner.scan(bars, sentiment=self.sentiment):
            if setup.entry_idx != last_idx:
                continue
            self._stop = setup.stop_price
            self._target = setup.target_price
            return [
                Signal(
                    asset=self.symbol,
                    kind=SignalKind.TARGET_WEIGHT,
                    value=-self.weight,
                    tag="flat_reversal_entry",
                )
            ]
        return []

    def on_fill(self, fill: Fill, ctx: StrategyContext) -> None:
        del fill, ctx

    def _is_short(self, ctx: StrategyContext) -> bool:
        pos = ctx.positions.get(self.symbol)
        return pos is not None and pos.qty < 0.0

    def _maybe_exit(self, frame: pl.DataFrame) -> list[Order | Signal]:
        if self._stop is None or self._target is None:
            return []
        high = float(frame["high"][-1])
        low = float(frame["low"][-1])
        if high < self._stop and low > self._target:
            return []
        tag = "flat_reversal_stop" if high >= self._stop else "flat_reversal_target"
        self._stop = None
        self._target = None
        return [Signal(asset=self.symbol, kind=SignalKind.TARGET_WEIGHT, value=0.0, tag=tag)]
