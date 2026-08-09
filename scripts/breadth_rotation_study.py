"""
Breadth rotation (RSP/SPY) research harness — reproducible end-to-end study.

Runs the full falsification pipeline for the equal-weight / cap-weight breadth
signal and prints a report that is meant to be read for a *negative* result as
readily as a positive one:

1.  Load and validate the pair (parquet-cached, explicit as-of stamp).
2.  Stationarity and long-memory battery on the log ratio.
3.  Purged, embargoed walk-forward of the pre-registered configuration.
4.  Ablations — trend only, reversion only — each registered as a trial.
5.  Deflated Sharpe over every trial the run actually performed, benchmarks,
    triple-barrier signal quality, by-year and by-regime breakdowns.

Usage
-----
    python scripts/breadth_rotation_study.py                       # US pair, live data
    python scripts/breadth_rotation_study.py --universe ucits      # UCITS proxy pair
    python scripts/breadth_rotation_study.py --synthetic           # offline surrogate
    python scripts/breadth_rotation_study.py --out results/        # persist frames

``--synthetic`` runs the identical pipeline against a generated surrogate with a
known regime sequence.  It exists so the harness can be exercised without market
access, and its numbers say only whether the machinery works — the surrogate is
built from the very stylised facts the thesis assumes, so it is a best case and
never evidence about the real series.  The report labels it as such.

Ablations, and why they are counted
-----------------------------------
The script evaluates three configurations and registers each in the trial
ledger, so the deflated Sharpe at the end is computed against a trial count the
run actually performed rather than one recalled afterwards.  If you sweep more
parameters, keep passing the same ledger — that is the whole point of it.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qufin.analysis.breadth import (  # noqa: E402
    UNIVERSES,
    BreadthConfig,
    PairPrices,
    SignalConfig,
    UniverseSpec,
    build_report,
    load_pair,
    memory_diagnostics,
    run_walk_forward,
    synthetic_pair,
    validate_pair,
)
from qufin.analysis.validation import TrialLedger  # noqa: E402
from qufin.data.calendars.nyse import NYSECalendar  # noqa: E402

_RULE = "═" * 78


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--universe",
        choices=sorted(UNIVERSES),
        default="us",
        help="which equal-weight / cap-weight pair to trade (default: us)",
    )
    p.add_argument("--start", default="2003-05-01", help="first date, YYYY-MM-DD")
    p.add_argument("--end", default=None, help="last date, YYYY-MM-DD (default: today)")
    p.add_argument(
        "--cache-dir",
        default="~/.cache/qufin/breadth",
        help="parquet cache location (default: ~/.cache/qufin/breadth)",
    )
    p.add_argument("--refresh", action="store_true", help="ignore the cache and refetch")
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="run against an offline surrogate with a known regime sequence",
    )
    p.add_argument("--seed", type=int, default=1, help="surrogate seed (--synthetic only)")
    p.add_argument("--out", default=None, help="directory to write result frames to")
    p.add_argument(
        "--no-ablations",
        action="store_true",
        help="evaluate only the pre-registered configuration",
    )
    return p.parse_args(argv)


def load(args: argparse.Namespace, universe: UniverseSpec) -> tuple[PairPrices, bool]:
    """Return the pair and whether it is synthetic."""
    if args.synthetic:
        prices, _ = synthetic_pair(universe, n_days=5600, seed=args.seed)
        return prices, True

    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC) if args.end else datetime.now(UTC)
    try:
        prices = load_pair(
            universe,
            start=start,
            end=end,
            cache_dir=Path(args.cache_dir).expanduser(),
            refresh=args.refresh,
        )
    except Exception as exc:  # vendor/network failures are common and worth naming
        raise SystemExit(
            f"Could not load {universe.breadth_symbol}/{universe.benchmark_symbol} "
            f"from the vendor: {exc}\n"
            f"Re-run with --synthetic to exercise the harness offline, or populate "
            f"the cache at {args.cache_dir} from another machine."
        ) from exc
    return prices, False


def evaluate(
    prices: PairPrices, config: BreadthConfig, ledger: TrialLedger, label: str
) -> tuple[float, object]:
    result = run_walk_forward(prices, config, ledger=ledger, label=label)
    print(
        f"  {label:<22} pooled OOS net Sharpe {result.pooled_sharpe:+.3f}  "
        f"({result.folds.height} folds)"
    )
    return result.pooled_sharpe, result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    universe = UNIVERSES[args.universe]
    prices, is_synthetic = load(args, universe)

    print(_RULE)
    print(
        f"BREADTH ROTATION — {universe.breadth_symbol} / {universe.benchmark_symbol} "
        f"({universe.name})"
    )
    print(_RULE)
    if is_synthetic:
        print(
            "\n*** SYNTHETIC SURROGATE ***\n"
            "These prices were generated from the stylised facts the thesis assumes\n"
            "(two persistent drift regimes plus a slow mean-reverting component).\n"
            "Any edge shown below is a property of the generator, not of the market.\n"
            "It shows the harness runs; it is not evidence for or against the signal.\n"
        )

    # ---- 1. data quality -------------------------------------------------
    calendar = NYSECalendar() if universe.name == "us" and not is_synthetic else None
    report = validate_pair(prices, calendar=calendar)
    print(report)
    print(f"  as-of: {prices.as_of:%Y-%m-%d %H:%M UTC}")
    if not report.ok:
        print(
            "\n  Data problems above are reported, not silenced. Interpret every "
            "downstream number with them in mind."
        )
    print()

    # ---- 2. does the series even support the thesis? ---------------------
    x = prices.log_ratio()
    diagnostics = memory_diagnostics(x, traded_horizon=63)
    print(diagnostics)
    print()

    # ---- 3 & 4. walk-forward, with ablations counted as trials -----------
    base = BreadthConfig(universe=universe)
    ledger = TrialLedger()

    print(_RULE)
    print("WALK-FORWARD (purged + embargoed, expanding)")
    print(_RULE)
    _, full = evaluate(prices, base, ledger, "trend + reversion")

    if not args.no_ablations:
        trend_only = replace(base, signal=SignalConfig(w_revert=0.0))
        revert_only = replace(base, signal=SignalConfig(w_trend=0.0))
        evaluate(prices, trend_only, ledger, "trend only")
        evaluate(prices, revert_only, ledger, "reversion only")

    print(f"\n{ledger.summary()}")
    print()
    print(full)
    print()

    # ---- 5. scorecard ----------------------------------------------------
    paths = full.paths  # type: ignore[attr-defined]
    scorecard = build_report(paths, ledger=ledger, diagnostics=diagnostics)
    print(_RULE)
    print(scorecard)
    print()

    regime = paths.regime
    print(_RULE)
    print("MODEL HEALTH")
    print(_RULE)
    print(f"  HMM refits                : {regime.n_refits}")
    print(f"  label switches handled    : {regime.label_flips}")
    print(f"  degenerate fits re-run    : {regime.degenerate_refits}")
    last = regime.fits[-1]
    print(f"  final state means (ΔX/day): {np.round(last.state_means, 6)}")
    print(f"  final persistence         : {np.round(last.persistence, 4)}")
    print(f"  expected regime duration  : {np.round(last.expected_duration, 0)} bars")
    print(f"  gate active on            : {paths.signal.gate_rate:.1%} of usable bars")

    if is_synthetic:
        print(
            "\nReminder: the numbers above come from a generated surrogate. Do not "
            "quote them as a result about RSP/SPY."
        )

    if args.out:
        out = Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        paths.to_frame().write_parquet(out / f"breadth_{universe.name}_paths.parquet")
        full.folds.write_parquet(out / f"breadth_{universe.name}_folds.parquet")  # type: ignore[attr-defined]
        scorecard.headline.write_parquet(out / f"breadth_{universe.name}_headline.parquet")
        scorecard.by_year.write_parquet(out / f"breadth_{universe.name}_by_year.parquet")
        pl.DataFrame(
            {"config": list(ledger.trials), "sharpe": list(ledger.trials.values())}
        ).write_parquet(out / f"breadth_{universe.name}_trials.parquet")
        print(f"\nWrote result frames to {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
