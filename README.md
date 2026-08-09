# qufin

A personal toolkit for quantitative analysis and modelling of financial market products, with a focus on performance. Built to support the development, training, and testing of trading strategies and models.

## Scope

- Pricing and analysis tools for financial instruments (equities, derivatives, fixed income, etc.)
- Data pipelines for market data ingestion and feature engineering
- Strategy backtesting and performance evaluation
- Statistical and machine learning models for signal generation
- Research notes as Jupyter notebooks

## Structure

```
qufin/
├── src/            # Core library code
├── notebooks/      # Research notes and exploratory analysis
├── tests/          # Unit and integration tests
├── data/           # Local data (not tracked by git)
└── docs/           # Reference documentation
```

## Studies

### Breadth rotation (RSP/SPY)

`qufin.analysis.breadth` — a research module testing whether the equal-weight vs
cap-weight S&P 500 ratio is a tradeable signal. Full write-up in
[`docs/breadth_rotation.md`](docs/breadth_rotation.md).

**Thesis.** `X_t = log(RSP_t / SPY_t)` proxies market breadth: it rises when the
average stock beats the mega-caps. Two claims are under test — (1) the series has
**persistent regimes**, so its trend is tradeable, and (2) it **mean-reverts at
the extremes** of a local range. Claim (2) is the fragile one: `X` has drifted
persistently for most of the last decade, so fading the range has been a standing
bet against a trend. The two are combined through an explicit gate so their
contributions can be priced separately, and the study runs both ablations.

**Pipeline.** Local linear trend Kalman filter for the level and the stretch `z`;
two-state Gaussian HMM on `ΔX`, refit quarterly on an expanding window;
gated trend/reversion blend; vol targeting and quarter-Kelly on the *spread*;
commission, half-spread, TER differential and borrow all charged explicitly.
Everything is **filtered, never smoothed**, and every model is fit strictly
before the bars it trades — enforced by
`tests/analysis/breadth/test_no_lookahead.py`, which re-runs the whole pipeline
on prefixes and asserts nothing changes retroactively.

**Validation** (`qufin.analysis.validation`, strategy-agnostic): purged and
embargoed walk-forward, triple-barrier labelling, deflated Sharpe with a
programmatic trial ledger, and matched-turnover random-sign benchmarks. Results
are reported gross *and* net, broken out by calendar year and by regime.

```bash
python scripts/breadth_rotation_study.py                    # US pair, live data
python scripts/breadth_rotation_study.py --universe ucits   # XDEW/CSPX (EU-reachable)
python scripts/breadth_rotation_study.py --synthetic        # offline surrogate
```

> **Status: no real-data result yet.** The development environment could not
> reach a price vendor (Yahoo returned HTTP 429 from the shared egress IP;
> stooq.com is blocked by egress policy), so the harness has only been exercised
> against a synthetic surrogate. Surrogate numbers demonstrate that the machinery
> works and are **not** evidence about RSP/SPY.

**Abandonment criteria are pre-committed** in
[§6 of the write-up](docs/breadth_rotation.md#6-when-to-abandon-the-signal) —
covering the reversion component, the trend component, and the signal as a whole.
They are not to be revised after seeing the data.

## Status

Early stage — structure and scope evolve as topics are explored.
