"""Cointegration pairs-trading screen, tuning, and out-of-sample validation.

Selects tradeable statistical-arbitrage pairs from a universe of
economically-linked names and pressure-tests them end to end with the qufin
toolkit:

1. ``analysis.screen_pairs``            — Engle-Granger cointegration screen
   (both orientations, p-ranked) on log prices, reporting hedge ratio and
   Ornstein-Uhlenbeck half-life.
2. ``models.OrnsteinUhlenbeck``         — reversion speed / equilibrium band of
   each surviving spread.
3. ``strategies.CointegrationPairsStrategy`` — causal rolling-EG backtest
   (orders at ``t`` fill at ``t+1``; no look-ahead).
4. Walk-forward + costs                 — parameters are tuned on each train
   slice only, scored on the next (out-of-sample) test slice net of a per-leg
   transaction cost, and the OOS folds are concatenated per pair.

Only names inside the same economic group are paired, so any cointegration is
structural rather than a data-mined coincidence.

Usage
-----
    uv run python scripts/pairs_screen.py --period 5y --cost-bps 5
    uv run python scripts/pairs_screen.py --symbols KO PEP XOM CVX --period 3y
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import asdict, dataclass
from itertools import combinations, product

import numpy as np
import polars as pl

from qufin.analysis.cointegration_screen import screen_pairs
from qufin.data.vendors import load_ohlc_many
from qufin.models.ou_process import OrnsteinUhlenbeck
from qufin.models.spread import spread
from qufin.strategies.cointegration_pairs import CointegrationPairsStrategy, PairsParams

_ANNUAL = math.sqrt(252.0)

# Candidate universe grouped by economic linkage — duopolies, sector peers, and
# macro-twin ETFs — so screening stays within a group and cointegration is
# structural rather than spurious.
GROUPS: dict[str, list[str]] = {
    "beverages": ["KO", "PEP"],
    "oil_majors": ["XOM", "CVX", "COP"],
    "gold": ["GLD", "GDX", "NEM", "GOLD"],
    "payments": ["V", "MA"],
    "home_improvement": ["HD", "LOW"],
    "megabanks": ["JPM", "BAC", "WFC", "C"],
    "airlines": ["DAL", "UAL", "AAL"],
    "sp500_etfs": ["SPY", "IVV", "VOO"],
    "telecom": ["VZ", "T"],
    "country_etf": ["EWA", "EWC"],
}

_ENTRY_GRID = (1.5, 2.0, 2.5)
_EXIT_GRID = (0.0, 0.5)
_ZWIN_GRID = (30, 45, 60)


@dataclass(slots=True)
class ScreenRow:
    pair: str
    beta: float
    p_value: float
    half_life_d: float
    backtest_sharpe: float
    live_z: float


@dataclass(slots=True)
class WalkForwardRow:
    pair: str
    folds: int
    oos_days: int
    oos_sharpe_net: float
    oos_totret_net_pct: float
    oos_maxdd_pct: float
    hit_rate_pct: float


def build_panel(symbols: list[str], *, period: str) -> pl.DataFrame:
    """Inner-join per-symbol closes into one ``timestamp + <symbol>...`` panel."""
    ohlcv = load_ohlc_many(symbols, period=period, interval="1d")
    panel: pl.DataFrame | None = None
    for sym, o in ohlcv.items():
        if o.data.height == 0:
            continue
        leg = o.data.select("timestamp", pl.col("close").alias(sym))
        panel = leg if panel is None else panel.join(leg, on="timestamp", how="inner")
    if panel is None or panel.height == 0:
        raise RuntimeError("no overlapping data returned for the requested symbols.")
    return panel.sort("timestamp")


def _make_params(entry_z: float, exit_z: float, zscore_window: int, refit: int) -> PairsParams:
    return PairsParams(
        fit_window=200,
        refit_every=refit,
        zscore_window=zscore_window,
        eg_alpha=0.10,
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=4.0,
        use_log_prices=True,
    )


def _net_returns(res: object, lo: int, hi: int, cost_per_unit: float) -> np.ndarray:
    """After-cost log returns over test rows ``[lo, hi)``.

    ``log_returns[t]`` pairs the position held at ``t`` with the bar ``t -> t+1``,
    so the cost of establishing ``pos[t]`` is charged against that same return.
    """
    log_returns: np.ndarray = res.log_returns  # type: ignore[attr-defined]
    n = log_returns.shape[0]
    d_py = np.abs(np.diff(res.pos_y, prepend=0.0))[:n]  # type: ignore[attr-defined]
    d_px = np.abs(np.diff(res.pos_x, prepend=0.0))[:n]  # type: ignore[attr-defined]
    hi = min(hi, n)
    turnover = (d_py + d_px)[lo:hi]
    return log_returns[lo:hi] - cost_per_unit * turnover


def _sharpe(r: np.ndarray) -> float:
    r = r[~np.isnan(r)]
    if r.size == 0:
        return 0.0
    std = float(np.std(r))
    return float(np.mean(r) / max(std, 1e-12) * _ANNUAL)


def screen(panel: pl.DataFrame, *, screen_alpha: float) -> list[ScreenRow]:
    """Cointegration screen restricted to intra-group pairs, then backtest each."""
    price_cols = [c for c in panel.columns if c != "timestamp"]
    present = set(price_cols)
    allowed = {
        frozenset((a, b))
        for members in GROUPS.values()
        for a, b in combinations([s for s in members if s in present], 2)
    }
    prices = panel.select(price_cols)
    results = screen_pairs(prices, method="engle_granger", alpha=screen_alpha, use_log=True)
    results = [r for r in results if frozenset((r.y, r.x)) in allowed]

    strat = CointegrationPairsStrategy(_make_params(2.0, 0.5, 45, 21))
    rows: list[ScreenRow] = []
    for r in results:
        y = prices[r.y].to_numpy()
        x = prices[r.x].to_numpy()
        try:
            bt = strat.run(y, x)
        except ValueError:
            continue
        finite_z = bt.z_score[~np.isnan(bt.z_score)]
        rows.append(
            ScreenRow(
                pair=f"{r.y}~{r.x}",
                beta=round(r.beta, 3),
                p_value=round(r.p_value, 4),
                half_life_d=round(r.half_life, 1),
                backtest_sharpe=round(bt.sharpe, 2),
                live_z=round(float(finite_z[-1]), 2) if finite_z.size else float("nan"),
            )
        )
    return rows


def _tune_on_train(y: np.ndarray, x: np.ndarray, a: int, b: int, cost: float) -> PairsParams:
    best_score = -math.inf
    best = _make_params(2.0, 0.5, 45, 21)
    for entry_z, exit_z, zwin in product(_ENTRY_GRID, _EXIT_GRID, _ZWIN_GRID):
        params = _make_params(entry_z, exit_z, zwin, 21)
        try:
            res = CointegrationPairsStrategy(params).run(y[a:b], x[a:b])
        except ValueError:
            continue
        score = _sharpe(_net_returns(res, 0, res.log_returns.shape[0], cost))
        if score > best_score:
            best_score, best = score, params
    return best


def walk_forward(
    panel: pl.DataFrame,
    pairs: list[tuple[str, str]],
    *,
    cost_bps: float,
    train: int,
    test: int,
    step: int,
) -> list[WalkForwardRow]:
    """Tune per fold on train, score net-of-cost on the OOS test slice."""
    cost = cost_bps * 1e-4
    rows: list[WalkForwardRow] = []
    for a_name, b_name in pairs:
        if a_name not in panel.columns or b_name not in panel.columns:
            continue
        y = panel[a_name].to_numpy()
        x = panel[b_name].to_numpy()
        n = y.shape[0]
        oos: list[np.ndarray] = []
        start = 0
        while start + train + test <= n:
            tr_a, tr_b, te_b = start, start + train, start + train + test
            params = _tune_on_train(y, x, tr_a, tr_b, cost)
            try:
                res = CointegrationPairsStrategy(params).run(y[tr_a:te_b], x[tr_a:te_b])
            except ValueError:
                start += step
                continue
            oos.append(_net_returns(res, train, train + test, cost))
            start += step
        if not oos:
            continue
        curve = np.concatenate(oos)
        cum = np.nancumsum(curve)
        traded = curve[curve != 0]
        rows.append(
            WalkForwardRow(
                pair=f"{a_name}~{b_name}",
                folds=len(oos),
                oos_days=int(curve.size),
                oos_sharpe_net=round(_sharpe(curve), 2),
                oos_totret_net_pct=round(float(np.nansum(curve)) * 100, 1),
                oos_maxdd_pct=round(float(np.nanmin(cum - np.maximum.accumulate(cum))) * 100, 1),
                hit_rate_pct=round(float(np.mean(traded > 0)) * 100, 0) if traded.size else 0.0,
            )
        )
    return rows


def ou_half_life(panel: pl.DataFrame, pair: str, beta: float, alpha: float) -> float:
    y_name, x_name = pair.split("~")
    y = np.log(panel[y_name].to_numpy())
    x = np.log(panel[x_name].to_numpy())
    ou = OrnsteinUhlenbeck(dt=1.0)
    ou.fit(spread(y, x, beta, alpha), method="ols")
    return float(ou.half_life)


def _print_table(title: str, rows: list) -> None:
    print(f"\n{title}")
    if not rows:
        print("  (none)")
        return
    frame = pl.DataFrame([asdict(r) for r in rows])
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=200):
        print(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="*", default=None, help="override the grouped universe.")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--screen-alpha", type=float, default=0.10)
    parser.add_argument("--cost-bps", type=float, default=5.0, help="per-leg round-turn cost.")
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--test", type=int, default=120)
    parser.add_argument("--step", type=int, default=120)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    warnings.filterwarnings("ignore")

    symbols = args.symbols or sorted({s for g in GROUPS.values() for s in g})
    print(f"Fetching {len(symbols)} symbols ({args.period} daily)…")
    panel = build_panel(symbols, period=args.period)
    print(
        f"Aligned panel: {panel.height} common bars "
        f"({panel['timestamp'].min()} -> {panel['timestamp'].max()})"
    )

    screened = screen(panel, screen_alpha=args.screen_alpha)
    _print_table(f"Cointegrated intra-group pairs (p<={args.screen_alpha}):", screened)

    # Only walk-forward the pairs with a genuine hedge ratio (|beta| not ~0) and a
    # tradeable half-life; a near-zero beta is an unbalanced, near-naked leg.
    tradeable = [
        tuple(r.pair.split("~"))
        for r in screened
        if abs(r.beta) > 0.1 and 5.0 <= r.half_life_d <= 60.0
    ]
    wf = walk_forward(
        panel,
        tradeable,  # type: ignore[arg-type]
        cost_bps=args.cost_bps,
        train=args.train,
        test=args.test,
        step=args.step,
    )
    _print_table(
        f"Walk-forward OOS, net of {args.cost_bps:.0f}bps/leg "
        f"(train={args.train}, test={args.test}, step={args.step}):",
        wf,
    )

    if args.json_out:
        payload = {
            "period": args.period,
            "bars": panel.height,
            "symbols": symbols,
            "screened": [asdict(r) for r in screened],
            "walk_forward": [asdict(r) for r in wf],
        }
        with open(args.json_out, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
