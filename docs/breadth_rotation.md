# Breadth rotation — RSP/SPY as a tradeable signal

Module: `qufin.analysis.breadth` · Harness: `qufin.analysis.validation`
Script: `scripts/breadth_rotation_study.py`

This is a **research module, not a strategy**. The deliverable is a validated or
falsified signal, and the harness is built so that "falsified" is a result it can
actually return.

---

## 1. Thesis under test

`X_t = log(RSP_t / SPY_t)` — the log ratio of the equal-weight to the cap-weight
S&P 500 — proxies market breadth. Rising `X` means the average stock is beating
the mega-caps (broadening); falling `X` means index performance is concentrating
in a few names (narrowing).

Two separable claims:

1. **Persistent regimes.** Institutional rebalancing flows arrive in waves, so
   the trend component of `X` is tradeable.
2. **Reversion at the extremes.** `X` mean-reverts from the edges of a
   locally-defined range.

Claim (2) is the fragile one. `X` has drifted persistently for most of the last
decade, so "buy the bottom of the range" has been a standing bet against a trend.
The two claims are combined through an **explicit gate** rather than a soft
blend, precisely so their contributions can be priced separately, and the study
script runs `w_revert = 0` and `w_trend = 0` ablations as a matter of course.

---

## 2. Pipeline

| Stage | Module | What it does |
|---|---|---|
| Data | `data.py` | Vendor-agnostic daily loader, parquet cache with an explicit as-of stamp, strict validation (gaps against the NYSE calendar, non-positive prices, forward-filled days). |
| Features | `features.py` | Local linear trend Kalman filter on `X`; state `[level, slope]`, diffuse init. Stretch `z_t = (X_t − level_t) / σ_t` with `σ` a causal EWMA of the residual. |
| Regime | `regime.py` | Two-state Gaussian HMM on `ΔX`, refit on an expanding window, filtered (online) state probabilities, label-switch canonicalisation. |
| Signal | `signal.py` | `s_t = clip(w_trend·(2p_broad−1) − w_revert·gate·tanh(z/k), −1, 1)`. |
| Sizing | `sizing.py` | Volatility targeting on the **spread**, fractional Kelly from out-of-sample estimates, no-trade band. |
| Costs | `costs.py` | Commission, half-spread, TER differential, borrow — all four, gross and net reported side by side. |
| Diagnostics | `diagnostics.py` | ADF, KPSS, Hurst over multiple scale bands, Lo–MacKinlay variance ratios. |
| Validation | `analysis/validation.py` | Purged + embargoed walk-forward, triple-barrier labels, deflated Sharpe, trial ledger, matched-turnover random benchmarks. |

### Look-ahead invariants

Every state used for trading is **filtered**, never smoothed, and every model is
fit strictly before the bars it is applied to. Concretely:

- The Kalman level at `t` conditions on `X_1..X_t` only. The RTS smoother gives a
  visibly nicer level and every value it produces at `t` conditions on data
  through `T`; backtesting on it does not produce a slightly optimistic result,
  it produces a fabricated one.
- The HMM in force at `t` was fit on `ΔX` strictly before `t`, and the state
  probability is a forward-only alpha recursion carried across refit boundaries.
- The volatility estimate, the Kelly Sharpe estimate, and the standardisation
  scale for the HMM all use past data only.
- A signal formed at `t` sets a position held over `t+1`.

These are enforced by `tests/analysis/breadth/test_no_lookahead.py`, which
re-runs the whole pipeline on prefixes and asserts nothing changes retroactively,
and by `features.assert_filtered_is_causal`. **Do not relax them to make a curve
look better.**

---

## 3. Parameters and their defaults

All configuration lives in `qufin.analysis.breadth._types`. Defaults were chosen
from first principles, not fitted — every deviation from them is a trial and
should be registered in a `TrialLedger`.

### `KalmanConfig`

| Parameter | Default | Rationale |
|---|---|---|
| `r_obs` | `2e-5` | Variance of one daily move in `X` (~45bp): one day of noise is treated as noise. |
| `q_level` | `1e-11` | Signal-to-noise `q/r` set so the level's half-life is ~63 bars (one quarter) — the horizon over which a regime is claimed to persist. |
| `q_slope` | `1e-13` | Two orders below `q_level`; the trend turns over on a multi-year scale. |
| `sigma_halflife` | `63` | Quarterly EWMA for the residual scale. |
| `sigma_min_periods` | `126` | `z` is NaN until the scale is a scale. |

Scaling `z` by the residual's **own** dispersion (not the innovation's) is what
makes the 1.5σ gate mean "1.5 of this series' typical deviations" independently
of the filter's gain. With the innovation scale, changing `q_level` would
silently retune the gate.

### `RegimeConfig`

| Parameter | Default | Rationale |
|---|---|---|
| `n_states` | `2` | Broadening / narrowing. |
| `min_train` | `756` | Three years before the first fit. |
| `refit_every` | `63` | Quarterly refit on an expanding window. Never a single full-sample fit. |
| `n_init` | `5` | Random restarts against a poor EM optimum. |
| `min_separation` | `0.05` | Below this the two states are statistically identical and the "regime" label carries nothing. |
| `min_persistence` | `0.5` | A state you leave on the next bar is an oscillation, not a regime. |

**Standardisation.** `ΔX` is divided by the first training window's standard
deviation before fitting. This is load-bearing: daily `ΔX` has variance ~7e-6,
while the covariance ridges inside `qufin.markov.ghmm` (1e-3 at init, 1e-4 in the
M-step) are sized for O(1) data. Applied to raw `ΔX` they exceed the true
variance by more than an order of magnitude, the emission densities become
indistinguishable, and EM converges to two identical states with a memoryless
transition matrix. The scale is taken once, from data preceding every bar the
model touches, so no look-ahead is introduced. **If you reuse `qufin.markov.ghmm`
on return-scale data elsewhere, you will hit this.**

**Label switching.** EM has no notion of which state is "state 0". Refit
quarterly and the raw labels permute at arbitrary dates, so a signal built on
`p[:, 0]` flips sign for reasons unrelated to the market. Every fit is
canonicalised by sorting states on the mean of `ΔX`; `RegimePath.label_flips`
counts how often that mattered.

### `SignalConfig`

| Parameter | Default | Rationale |
|---|---|---|
| `w_trend` | `1.0` | Trend term drives the signal by default. |
| `w_revert` | `0.5` | Reversion contributes at most half a unit. |
| `gate_threshold` | `1.5` | Reversion is live only beyond 1.5σ of stretch — a hard switch, so its contribution is attributable. |
| `tanh_scale` | `1.0` | Saturates the reversion term at extreme `z`. |

### `SizingConfig`

| Parameter | Default | Rationale |
|---|---|---|
| `max_vol_target` | `0.10` | Cap on annualised spread vol. |
| `kelly_fraction` | `0.25` | Quarter Kelly. For a continuous bet the Kelly-optimal portfolio volatility equals the Sharpe ratio, so the sleeve targets `0.25 × SR_oos`. |
| `prior_sharpe` | `0.40` | Stand-in before `kelly_warmup` bars of realised returns exist. |
| `kelly_warmup` | `252` | One year of out-of-sample returns before the Kelly estimate is trusted. |
| `vol_halflife` | `63` | Causal EWMA of the **spread's** vol, not the legs'. |
| `max_leverage` | `2.0` | Hard cap. |
| `rebalance_band` | `0.10` | No-trade zone, so the book does not churn on `s_t` noise. |

Vol targeting is applied to the spread, never the legs: RSP and SPY each run at
~18% vol and are ~95% correlated, so combining leg vols would size the book an
order of magnitude too large. The Kelly recursion (sizing depends on returns
depends on sizing) is broken by computing the Sharpe from the *unlevered* signal
return series, which is scale-invariant.

### `ValidationConfig`

| Parameter | Default | Rationale |
|---|---|---|
| `train_size` | `1260` | Five years. |
| `test_size` / `step` | `252` | One-year, non-overlapping test windows. |
| `embargo` | `315` | `5 × sigma_halflife` — five EWMA half-lives leaves ~3% of the training weight. `BreadthConfig` **refuses to construct** with a shorter embargo than `effective_memory_bars` returns. |
| `purge` | `21` | Matches `barrier_horizon`; removes training rows whose labels reach into the test window. |
| `barrier_horizon` | `21` | Triple-barrier vertical barrier. |

Purge and embargo do different jobs and are carved from different places. Purge
comes out of the **training tail** (label overlap). Embargo is a **dead zone
between the windows** (feature memory). Total separation is `purge + embargo`.

### `UniverseSpec` — costs per pair

| | `US_PAIR` (RSP/SPY) | `UCITS_PAIR` (XDEW/CSPX) |
|---|---|---|
| Equal-weight TER | 0.20% | 0.20% |
| Cap-weight TER | 0.0945% | 0.07% |
| **TER drag** | **~10.6bp/yr** | **~13bp/yr** |
| Commission per leg | 0.5bp | 2.0bp |
| Half-spread per leg | 1.0bp | 7.5bp |
| Borrow (EW / CW short) | 50 / 30bp | 150 / 40bp |

The UCITS pair exists because the US-listed ETFs are not accessible to an EU
retail investor. It is a **configuration parameter**, not a fork — the same code
path runs both, and its worse spreads and borrow are the point of modelling it
separately.

**The TER differential is structural and signed.** Holding the equal-weight fund
costs `breadth_ter`; shorting the cap-weight fund *earns back* `benchmark_ter`.
So a long-breadth book pays the difference every calendar day and a short-breadth
book collects it: the drag is `(breadth_ter − benchmark_ter) × w`, signed by `w`,
not by `|w|`. At ~11bp/yr on the US pair it is the same order of magnitude as any
plausible gross edge, which is why it is modelled as a continuous accrual rather
than folded into one blended cost number. Fees accrue on **calendar** days — a
Friday position pays the weekend.

---

## 4. Running the study

```bash
python scripts/breadth_rotation_study.py                    # US pair, live data
python scripts/breadth_rotation_study.py --universe ucits   # UCITS proxy pair
python scripts/breadth_rotation_study.py --synthetic        # offline surrogate
python scripts/breadth_rotation_study.py --out results/     # persist frames
```

The script prints, in order: data validation, the stationarity battery, the
walk-forward with ablations, the deflated Sharpe over the trials the run actually
performed, benchmarks, triple-barrier signal quality, by-year and by-regime
breakdowns, and a plain-language conclusion.

`--synthetic` runs the identical pipeline against a generated surrogate with a
known regime sequence. It exists so the harness can be exercised without market
access. **Its numbers say only that the machinery works** — the surrogate is
built from the very stylised facts the thesis assumes, so it is a best case and
is never evidence about the real series. The script labels every synthetic run
as such, twice.

---

## 5. Results status

> **No result about the real RSP/SPY series has been produced yet.**
>
> The environment this module was developed in could not reach a price vendor:
> Yahoo Finance returned HTTP 429 to every request from the shared egress IP, and
> stooq.com is blocked by egress policy. The harness has therefore only been run
> end to end against the synthetic surrogate.
>
> **Do not read the surrogate numbers as evidence for the signal.** Run
> `scripts/breadth_rotation_study.py` on a machine with vendor access and record
> the real output here before drawing any conclusion.

What the surrogate run *does* establish:

- The pipeline is causal end to end (prefix runs reproduce full-sample values
  exactly), the HMM recovers a known regime sequence at ~85–95% accuracy, the
  cost accrual is arithmetically correct, and the fold geometry purges and
  embargoes as specified.
- Even on a surrogate deliberately built to contain the thesis, the strategy sits
  at roughly the 80th percentile of matched-turnover random-sign signals — short
  of the 95th — and its deflated Sharpe over three trials is below 0.5. That is
  the harness behaving as designed: a favourable generator is not enough to clear
  the bar, so a marginal real result will not clear it either.

---

## 6. When to abandon the signal

These are the pre-committed kill criteria. If the real-data run trips any of
them, the corresponding claim is dead and **is not to be revived by tuning
parameters until the curve improves.**

**Abandon the reversion component (claim 2) if:**

- ADF fails to reject a unit root in `X` at 5% **and** KPSS rejects stationarity
  at 5%, over the full sample and over the most recent decade; or
- the Hurst exponent is ≥ 0.5 across the 21–252 bar band with a log-log fit R²
  above 0.95 (a clean estimate saying the series trends at the traded horizon); or
- the Lo–MacKinlay variance ratio at q = 63 is not significantly below 1; or
- the AR(1) half-life of `X` exceeds a quarter of the sample; or
- the `w_trend = 0` ablation produces a pooled out-of-sample Sharpe ≤ 0.

**Abandon the trend component (claim 1) if:**

- the `w_revert = 0` ablation produces a pooled out-of-sample Sharpe ≤ 0; or
- `RegimePath.degenerate_refits` exceeds a quarter of all refits — the series
  does not support a two-regime description at all; or
- performance is statistically indistinguishable across the `broadening` /
  `narrowing` / `uncertain` buckets in the by-regime table. The regime model is
  then contributing nothing and whatever return exists comes from somewhere else.

**Abandon the whole signal if any of:**

- the net-of-cost pooled out-of-sample Sharpe is ≤ 0 (a gross-only edge is a
  finding about frictions, not a strategy — record it and stop); or
- the deflated Sharpe probability is below 0.95 against an honest trial count; or
- the strategy does not exceed the 95th percentile of matched-turnover
  random-sign signals; or
- removing the single best calendar year drives the pooled Sharpe below 0.2 (a
  2020-only edge); or
- fewer than 60% of full test years are positive; or
- the UCITS pair's net Sharpe is ≤ 0 while the US pair's is positive — the signal
  is then real but not reachable from the account that would trade it, which for
  this purpose is the same as not existing.

**Not grounds for abandonment, and not grounds for celebration either:** a good
result on the synthetic surrogate.

---

## 7. Known limitations

- The HMM's online filter restarts its alpha vector at `min_train` rather than
  carrying it from the first observation. Filtering the pre-`min_train` bars would
  require applying the first model to data it was fit on. The alpha converges
  within a few dozen bars, so the cost is a slightly diffuse prior at the start of
  the usable sample.
- The backtest is close-to-close daily with no execution model. Modelling
  intraday fills would add precision the data cannot support.
- Financing beyond the borrow spread is not modelled: a dollar-neutral book funds
  the long leg with the short proceeds, and inventing a carry number would flatter
  or penalise the result arbitrarily.
- Borrow availability is assumed. For a small equal-weight UCITS fund that
  assumption is optimistic, and the 150bp default is a guess, not a quote.
- Both `UniverseSpec` cost schedules are estimates. They should be replaced with
  the actual commission schedule and observed spreads of the account that would
  trade this before any capital decision.
