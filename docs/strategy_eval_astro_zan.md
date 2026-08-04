# Strategy evaluation — "Astro Zan" (@alshfaw) hybrid geometry/volatility system

Assessment of a publicly-described discretionary system against the existing `qufin`
toolkit, to decide which components (if any) are worth implementing.

**Verdict:** three components are worth building, one of them mainly as a means of
falsifying the rest. The astrological timing layer is not worth implementing as a
signal. Most of the system's specific claims are paywalled and therefore untestable.

---

## 1. Screening criterion

A component is worth adding only if it is:

1. **Specified precisely enough to implement without discretion** — a rule someone else
   can reproduce from the description alone.
2. **Falsifiable on data we can obtain**, and
3. **Not already covered** by an existing `qufin` subpackage.

The system as described fails (1) on most of its edge: exact levels, the ORM oscillator
mechanics, and the "blueprints" are explicitly reserved for paid subscribers. What can be
evaluated is the publicly-described scaffolding, not the proprietary core. That is the
central limitation of this whole exercise — a favourable assessment of any component
below is an assessment of the *idea*, not of this practitioner's implementation of it.

---

## 2. Component-by-component

### 2.1 VAXTRO / AstroEconomics — **reject as a signal**

Planetary conjunctions, full moons, solstices, solar activity, and numerology used as
timing triggers for VIX expansion and equity downside.

Reasons to reject:

- **No mechanism.** Unlike, say, the options-positioning components below, there is no
  proposed channel by which planetary geometry reaches an order book. Absent a mechanism,
  the prior on a discovered effect being data-mined is very high.
- **Enormous researcher degrees of freedom.** Dozens of bodies × dozens of aspect types ×
  multiple orbs, and the description already concedes "occasional ±1-day shifts". A ±1-day
  window on a set of candidate dates that dense makes the claim close to unfalsifiable as
  stated — with enough aspect types you can find an astronomical event within one day of
  literally any date.
- **Lunar/calendar effects are the textbook example of a literature that did not
  replicate.** Published lunar-cycle return anomalies shrank or vanished out of sample and
  after multiple-testing correction.
- **Selection bias in the public record.** Announced-in-advance dates are only visible via
  the poster's own retrospective scoring. Unfavourable outcomes are re-labelled
  ("shakeout", "±1 day"), which is an unfalsifiable scoring rule.

One caveat worth stating honestly: the *format* of the claim is unusually testable. It is
a pre-announced, date-indexed binary event with a stated direction. That is a much better
epistemic position than most discretionary calls, and it is the reason for the
recommendation in §2.3 — build the tester, not the signal.

**Do not** add an ephemeris dependency or astro features to `src/`.

### 2.2 VIX Ladder / volatility term structure — **accept; this is the real gap**

The strongest component, and the largest genuine hole in the toolkit. `grep` across
`src/` returns **zero** hits for `vix`, `contango`, `backwardation`, or `term_structure`.
The repo has excellent *realized* volatility machinery (`timeseries/realized.py`,
`timeseries/garch/`) and no *implied* volatility term-structure machinery at all, despite
having a full options package.

The publicly-documented, reproducible parts of this component are well-supported in the
literature and independent of the proprietary framing:

| Quantity | Note |
|---|---|
| Term-structure slope (VIX9D / VIX / VIX3M / VIX6M) | Contango vs backwardation state; slope as a regime filter has real published support |
| Roll yield on the VIX futures curve | The mechanical driver of VXX/SVIX decay — directly relevant since the system trades those products |
| Variance risk premium (VIX − realized vol) | Cheap to build: realized vol already exists in `timeseries/realized.py` |
| VVIX / VIX ratio, VIX1D | Vol-of-vol and same-day vol regime |
| Percentile-ranked VIX and compression/expansion state | The defensible core of "compression → expansion"; a rolling percentile + realized-range compression measure, not a chart pattern |

Suggested shape: a new `src/qufin/volatility/` subpackage (term structure, roll yield,
VRP, regime state) following the standard `_types.py` / `__init__.py` conventions, fed by
a small vendor helper — yfinance already serves `^VIX`, `^VIX3M`, `^VIX9D`, `^VVIX`, so
the data path is nearly free.

**One hard caveat that must be respected in implementation:** SPX returns and VIX changes
are contemporaneously correlated around −0.7 to −0.8. That correlation is *mechanical*,
not predictive — VIX is computed from option prices that move with spot. Any signal built
here must consume strictly lagged VIX data or it will backtest beautifully and fail live.
`trading/engine/` already enforces the look-ahead invariant, and
`tests/trading/engine/test_lookahead.py` guards it; a term-structure feature must be wired
through that path rather than joined naively onto a bar frame.

The "megaphones, support lines, linear growth trends" chart-pattern framing of the VIX
Ladder adds nothing and should be dropped — keep the term-structure quantities.

### 2.3 Event-date study framework — **accept, as infrastructure**

The toolkit has `trading/training/walk_forward.py` and `trading/evaluation/` but no
general way to ask *"do returns on this labelled set of dates differ from baseline, after
accounting for how many hypotheses I tried?"*

This is worth building on its own merits — it is what you need for FOMC days, OpEx and
quad-witching, month-end and turn-of-month, earnings dates, and CPI prints, none of which
the repo currently handles. It also happens to convert §2.1 from an argument into a
measurement: feed it a list of announced VAXTRO dates and it returns an effect size, a
confidence interval, and a multiple-testing-adjusted p-value.

Minimum useful contents: event-window abnormal return and abnormal-vol computation,
a block-bootstrap or randomisation null (returns are not i.i.d., so a plain t-test
overstates significance), and Benjamini–Hochberg or similar correction across the
candidate-event dimension.

This is the recommendation I would prioritise first, because it makes every later
"is this signal real?" question cheap to answer.

### 2.4 Options positioning / crowding — **accept, narrow scope**

The claim that one-sided positioning is a risk factor that can trigger a shakeout *even
when the directional thesis is right* is a real, documented effect, and it is the most
sophisticated idea in the system.

The toolkit already has the hard part: `options/gex/` covers dealer exposure, zero-gamma
flip, call/put walls, and max pain, and `CHAIN_SCHEMA` already carries `open_interest`
and volume. What is missing is a small crowding layer on top:

- Put/call ratio by volume and by open interest, with rolling percentile ranks
- OI concentration / one-sidedness score across the strike grid
- Risk-reversal skew (25-delta put IV − call IV), computed from the existing `options/iv.py`

Cheap to build, fits the existing package conventions, and unlike the geometry layer it
has a clear mechanism (dealer hedging flows and forced unwinds). Note that CheddarFlow is
a paid vendor with no public API — build these from the option chains the repo already
fetches rather than taking a vendor dependency.

### 2.5 Geometry, Fibonacci, harmonics, wave counts — **mostly reject; already covered**

- **Trendlines / channels / multi-touch levels ("electric fence").** The defensible core —
  a level is stronger when it has rejected price more times — is already implemented:
  `indicators/support_resistance.py` clusters swing pivots into levels, and `wyckoff/swings.py`
  supplies the pivots. Adding a *touch-count and rejection-magnitude score* to those
  clustered levels is the one worthwhile increment here, and it is a small change to an
  existing module rather than a new component. `volatility.py` already covers Donchian,
  Keltner, and Bollinger channels.
- **Fibonacci retracements (78.6%) and extensions (2.00x).** `fibonacci_pivot_points`
  already exists. Swing-anchored retracement/extension levels are a trivial addition and
  fine as a *level-generation convenience*, but the evidence that specific Fibonacci
  ratios have predictive power beyond "the prior swing high/low is a level" is weak. Do
  not encode them as signals.
- **Wedges, ending diagonals, apex points, harmonics, Wave 5 counts.** Reject. Elliott
  wave counting is not reproducible between analysts — which fails criterion (1) outright —
  and "geometric perfection" is a description of a chart after the fact, not a rule.

### 2.6 Discretionary overlay — **not implementable**

Trade selection is explicitly discretionary, and the exact levels and oscillator
mechanics are paywalled. Nothing here can be backtested, which also means the system's
public track record cannot be verified. Treat any performance claim accordingly.

---

## 3. Recommendation

Build, in order:

1. **Event-date study framework** (`trading/evaluation/` or a new `analysis/events.py`) —
   highest leverage, useful far beyond this system, and it settles §2.1 empirically.
2. **`qufin/volatility/` term-structure subpackage** — the clearest genuine gap in the
   toolkit; strictly-lagged inputs only.
3. **Options crowding metrics** on top of the existing `options/gex/` machinery.

Skip: astro timing, wave/harmonic counting, and the chart-pattern framing of the VIX
Ladder. Optionally add touch-count scoring to the existing S/R levels and swing-anchored
Fibonacci levels, treating both as level generators rather than signals.

Net: the system's *volatility and positioning* instincts point at two real holes in
`qufin`. Its timing layer does not survive contact with the screening criteria, and its
geometry layer is largely reinventing modules the repo already has.
