# Volatility structure (`qufin.volatility`)

Implied-volatility structure analysis: the shape of the vol curve, where the
level sits in its own history, and the wedge between what options charged and
what the underlying delivered.

This complements the *realized* volatility machinery already in
`qufin.timeseries` (`realized.py`, `garch/`). That package answers "how much did
it move?"; this one answers "what was the market charging, across tenors, and
how does that compare?"

---

## 1. Layout

| Module | Contents |
|---|---|
| `_types.py` | `VolCurve`, result containers, `VIX_TENORS`, unit conventions |
| `_kernels.py` | numba loops: rolling percentile rank, forward realized vol |
| `term_structure.py` | Slope, contango/backwardation, roll yield, constant-maturity interpolation, curve PCA |
| `regime.py` | Trailing percentile / z-score, compression score, regime labels |
| `vrp.py` | Variance risk premium — ex-ante (tradeable) and ex-post (research) |
| `cones.py` | Realized-volatility cones by horizon |
| `features.py` | Lag-safe feature frames for backtests |
| `data/yfinance.py` | Cboe index history |

---

## 2. Units and conventions

- **Index points**, not decimals: `VIX = 18.5` means 18.5%. Functions are
  scale-consistent, so decimals work if used uniformly. Only
  `variance_risk_premium` cares, and it takes explicit `implied_scale` /
  `realized_scale` (defaults: implied in points, realized in decimals).
- **Tenors in calendar days**, 365-day year — matching Cboe's own
  constant-maturity construction.
- Interpolation across tenors is **linear in total variance** (`σ²·T`) by
  default. This is how Cboe blends two listed expirations into VIX itself, and
  the only convention under which implied variance stays additive in time. Pass
  `in_variance=False` for naive linear-in-vol.
- Tenors outside the quoted grid are **clamped, never extrapolated**. A variance
  curve extended past its last quoted point is not information.

---

## 3. Term structure

```python
from qufin.volatility import term_structure
from qufin.volatility.data import load_vol_complex

vix = load_vol_complex(("^VIX", "^VIX3M"), period="10y")
ts = term_structure(vix["^VIX"], vix["^VIX3M"])   # 30d vs 93d by default

ts.ratio[-1]       # far / near — above 1 is contango
ts.spread[-1]      # far - near, in index points
ts.slope[-1]       # spread per 30 days of tenor gap
ts.roll_yield[-1]  # annualised carry of a LONG vol position
ts.state[-1]       # CurveState.CONTANGO | BACKWARDATION | FLAT
```

`roll_yield` is signed from the long-volatility side: negative in contango —
the structural bleed that decays VXX and friends — and positive when the curve
inverts. Flip the sign for the short-vol leg.

`curve_state(..., flat_band=0.02)` adds a dead zone around parity so the label
does not flicker when the ratio hovers at 1.

### Full curve

With three or more tenors:

```python
from qufin.volatility import curve_panel, constant_maturity, curve_pca

vix = load_vol_complex(period="10y")        # 9D / 30D / 3M / 6M
tenors, levels = curve_panel(vix)           # ascending, regardless of frame order

cm45 = constant_maturity(levels, tenors, 45.0)
pca  = curve_pca(levels, tenors)
pca.explained_variance_ratio                # level / slope / curvature
```

On a vol curve PC1 is a near-parallel level shift (typically 99%+), PC2 a slope
tilt whose loadings change sign across the grid, PC3 curvature. Check
`explained_variance_ratio` before reading anything into PC3 — on short samples
its loadings are usually noise. Loading signs are anchored so the
largest-magnitude element is positive, making scores comparable across refits.

---

## 4. Regime

A raw VIX print means little on its own — 20 is high in 2017 and low in 2009.
What matters is its position in its own trailing distribution.

```python
from qufin.volatility import vol_regime

reg = vol_regime(vix["^VIX"], window=252)
reg.percentile[-1]   # rank within the trailing year, [0, 1]
reg.state[-1]        # COMPRESSED | NORMAL | ELEVATED | STRESSED
reg.compression[-1]  # fast dispersion / slow dispersion
```

`compression_score` formalises "compression precedes expansion" without chart
discretion: it is the ratio of a fast dispersion estimate to a slow one. Note
what it does *not* claim — a low reading says the market is coiled, not which
way it uncoils. It is a state variable, not a direction.

---

## 5. Variance risk premium — and the trap

Implied vol sits persistently above subsequent realized vol; that wedge is the
engine behind short-vol strategies. There are two ways to measure it, and the
difference is the whole point:

```python
from qufin.volatility import ex_ante_vrp, ex_post_vrp

ante = ex_ante_vrp(vix["^VIX"], spy_close, window=21)   # tradeable
post = ex_post_vrp(vix["^VIX"], spy_close, horizon=21)  # research only
```

- **`ex_ante_vrp`** compares implied at `t` with realized over the window
  *ending* at `t`. Everything is known at `t`. This is the only form admissible
  as a backtest feature.
- **`ex_post_vrp`** compares implied at `t` with realized over the window
  *starting* at `t`. This is the academically standard measurement and answers
  "was vol expensive?" — but it is forward-looking. The result carries
  `forward_looking=True`, and `embed_vrp` refuses it.

Confusing the two produces a backtest with a superb Sharpe ratio and no
tradeable content, because the ex-post series encodes the realized volatility it
was built from.

---

## 6. Look-ahead discipline

**This is the failure mode this subpackage is built to prevent.**

Implied-vol indices are computed from option prices that move with spot. The
correlation between same-bar S&P returns and same-bar VIX changes is roughly
−0.7 to −0.8, and it is *mechanical*, not predictive. A model fed same-bar VIX
changes will find it, report an excellent Sharpe, and fail live.

Every function in `term_structure`, `regime` and `cones` is contemporaneous by
design — a ratio at bar `t` describes the curve at the close of `t`. Do not join
those columns straight onto bar `t`'s return. Use:

```python
from qufin.volatility import vol_structure_features, join_on_bars

feats = vol_structure_features(
    vix["timestamp"], vix["^VIX"], vix["^VIX3M"],
    underlying_close=spy_close,
    lag=1,                       # default
)
enriched = join_on_bars(spy_bars.data, feats)
```

`vol_structure_features` shifts every derived column by `lag` bars, so row `t`
carries only what was observable at the close of `t − lag`. This extends the
invariant `trading/engine/` already enforces on bars
(`tests/trading/engine/test_lookahead.py`) to the exogenous vol panel, which the
engine cannot police on its own. `lag=0` is available for charting and research
— never pass it to a backtest.

`join_on_bars` uses a **backward** `join_asof`: a bar whose exact timestamp is
missing from the vol panel picks up the most recent *earlier* observation, never
a later one. A plain equality join would silently drop those bars; a forward
join would leak.

---

## 7. Volatility cones

```python
from qufin.volatility import volatility_cone

cone = volatility_cone(spy_close)   # 5/10/21/63/126/252-bar horizons
cone.as_frame()
```

Short-horizon realized vol is far more dispersed than long-horizon realized vol,
so a 25% reading at 5 days and at 252 days sit in completely different places in
their own distributions. Plotting the quantiles against horizon gives the
characteristic narrowing funnel.

Caveat: horizons are estimated from **overlapping** windows, so the quantiles
come from serially dependent samples. That is the conventional construction and
fine for describing the distribution, but the effective sample size is far below
the row count — do not attach confidence intervals without accounting for the
overlap.

---

## 8. Data

`load_vol_complex` fetches and aligns several Cboe indices on `timestamp`.

- Default complex is `^VIX9D` / `^VIX` / `^VIX3M` / `^VIX6M`.
- `^VIX1D` is excluded by default — only published from 2023, with patchy
  yfinance coverage. Request it explicitly and expect a short series.
- `^VVIX` (exposed as `VOL_OF_VOL`) is vol-of-vol, not a point on the term
  structure, and is excluded from curve construction.
- `how="inner"` (default) keeps only dates present in every series, so every row
  is a complete curve — which `curve_panel` and `curve_pca` need. `how="full"`
  keeps the union with nulls.
