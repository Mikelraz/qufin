# Rambus Inc. (NASDAQ: RMBS) — Investment Analysis

**As of 31 July 2026 close · $91.03 · market cap ~$10.0bn · EV ~$9.2bn**

Reproduce every number in this note with:

```bash
python scripts/rmbs_analysis.py            # fetches and caches daily bars
python scripts/rmbs_analysis.py --price 75 # re-price the reverse DCF
```

---

## 1. Verdict

**Constructive on the business, neutral on the stock at $91.** Rambus is a
genuinely good asset — a three-player oligopoly position, ~80% blended gross
margin, 45% non-GAAP operating margin, $825mm net cash, zero debt, and
contracted licensing revenue running to 2029–2034. It is not, however, a cheap
one: at $91 the market is discounting **~14% annual free-cash-flow growth for
ten years** (~17% once stock compensation is charged against owners). That is
roughly the growth rate the business is currently delivering, so the price
embeds full execution with no margin of safety.

The interesting part of the setup is *why* the stock is 48% below its June high
while the memory complex is at record levels. The answer is not that the
business broke. It is that the market spent H1 2026 pricing Rambus as a
levered play on the DRAM supercycle, and Q2 results demonstrated that it is
not one. That repricing is largely rational, and it is not obviously finished.

| | |
|---|---|
| Stance | Hold; accumulate below ~$75 |
| Attractive entry band | $67–80 (implied FCF growth drops to 9.5–11%) |
| What breaks the bear case | Evidence of the 2027 MRDIMM content ramp landing early |
| What breaks the bull case | Product revenue decelerating below ~10% y/y, or a royalty step-down at the 2029 Micron renewal |
| Position sizing | Small. 80% realised volatility, 9.7% daily ATR |

---

## 2. What Rambus actually sells

Three revenue lines with completely different economics — conflating them is
the single most common error in the sell-side narrative on this name.

| Line | TTM | Share | Gross margin | Driver |
|---|---:|---:|---:|---|
| Product (memory interface chips) | $377.3mm | 50% | ~62% | Server DIMM **units** × content per DIMM |
| Royalty (patent licensing) | $290.4mm | 38% | ~96% | Contracted fixed-term agreements |
| Contract & other (silicon IP) | $88.6mm | 12% | ~96% | IP design wins, engineering milestones |
| **Total** | **$756.3mm** | | **~80%** | |

**Products** are DDR5 registering clock drivers (RCD) plus the companion chips
that surround them — PMICs, SPD hubs, temperature sensors, data buffers.
Rambus holds roughly **45% share of the DDR5 RCD market**, with Montage
Technology at 40–45% and Renesas at 10–15%; those three control >95% of the
market. The barrier is real: JEDEC standards participation, high-speed analog
capability, and three-to-five-year qualification cycles at the module makers.

**Royalties** come from patent licences with the DRAM makers. The renewal
calendar is the thing to know: **Micron through late 2029, Samsung through late
2033, SK hynix through mid-2034.** These are fixed-consideration agreements —
they do *not* scale with the licensee's revenue.

**Silicon IP** is memory controller IP (HBM4/HBM4E controllers, PCIe, CXL,
security IP) licensed to accelerator designers.

---

## 3. The central question: is this a memory-cycle stock?

The market said yes in June and no in July. The data says no.

The DRAM market is in a violent supercycle — spot prices up several hundred
percent year on year, contract DDR5 up ~90% quarter on quarter in Q1 2026, as
Samsung, SK hynix and Micron divert wafer capacity to HBM. Look at what that
did to the tape over twelve months:

| Symbol | 1y return | 1y vol | max drawdown | β vs SOXX | corr |
|---|---:|---:|---:|---:|---:|
| **RMBS** | **+23.1%** | 80.2% | −51.5% | 1.36 | 0.75 |
| SOXX | +110.3% | 44.4% | −29.0% | 1.00 | 1.00 |
| MU | +654.1% | 81.1% | −39.1% | 1.47 | 0.82 |
| SNPS | −38.6% | 56.8% | −41.5% | 0.38 | 0.27 |
| CDNS | −6.7% | 39.6% | −28.8% | 0.38 | 0.42 |

Micron septupled. Rambus took Micron's volatility and a quarter of SOXX's
return. The reason is structural, and it follows directly from the revenue
table above:

1. **Product revenue is priced per unit, not per bit.** An RCD sells for a few
   dollars whether the DRAM on the module costs $500 or $3,000. Rambus
   captures DIMM *units* and content per DIMM. It captures none of the price.
2. **Royalties are contractually fixed.** Micron's revenue hitting a record
   $23.9bn does not move a fixed-consideration licence signed in 2024.
3. **The shortage is a mild headwind to units.** Wafer capacity redirected to
   HBM is capacity not making mainstream DDR5 — and **HBM stacks do not use
   RCDs or data buffers.** Rambus monetises HBM through controller *IP*, which
   sits in the smallest and slowest-growing of its three lines.

So the correct frame is: Rambus is a **server-DIMM content compounder with a
licensing annuity attached**, correlated to AI capex through DIMM demand but
structurally insulated from DRAM pricing in both directions. That is a decent
business. It is not a memory-cycle call option, and roughly $80 of share price
was paid for the belief that it was.

---

## 4. What Q2 2026 actually showed

Headline: record revenue $207.4mm (+20.4% y/y), record product revenue
$99.2mm (+22% y/y), non-GAAP EPS $0.77 (+24% y/y), beats on every line. The
stock fell 9.0% the next session and 5.6% the one after. That looks irrational
until the beat is decomposed against the guidance given three months earlier.

| Line | Q2 guide (mid) | Q2 actual | Beat | Share of beat |
|---|---:|---:|---:|---:|
| Product | $98.0mm | $99.2mm | +$1.2mm | 10% |
| Royalty | $75.0mm | $84.2mm | **+$9.2mm** | **74%** |
| Contract & other | $22.0mm | $24.0mm | +$2.0mm | 16% |
| **Total** | **$195.0mm** | **$207.4mm** | **+$12.4mm** | |

Three-quarters of the beat came from the **lumpiest, least repeatable** line —
and management immediately guided royalty back down:

| | Q2 2026 actual | Q3 2026 guide (mid) | q/q |
|---|---:|---:|---:|
| Revenue | $207.4mm | $213.0mm | +2.7% |
| Royalty | $84.2mm | $72.0mm | **−14.5%** |
| Contract & other | $24.0mm | $28.0mm | +16.7% |
| Product (implied) | $99.2mm | **$113.0mm** | **+13.9%** |

Strip the royalty true-up and Q2 was an in-line quarter with a strong product
line. That is the whole story of the sell-off, and the market read it
correctly.

The genuinely good news is buried in the same table: **implied Q3 product
revenue of ~$113mm is +13.9% sequential and ~+21% year on year, accelerating.**
The chip business is working.

### The margin cost of that success

Rambus' blended gross margin is ~80% only because 50% of revenue is
near-costless licensing. The Q2 bridge:

```
Revenue                       $207.4mm
GAAP cost of revenue          $(42.0)mm
Gross profit                  $165.4mm   → 79.7% blended

  Product      $99.2mm @ ~62%  →  $61.5mm
  Royalty+IP  $108.2mm @ ~96%  → $103.9mm
```

Product mix ran 48% of revenue in Q2 and is implied at ~53% in Q3. Every point
of mix shift toward product costs ~34bps of blended gross margin, so that step
alone is ~−170bps. This is the structural tension in the story: **the fastest-
growing line is the lowest-margin one.** Non-GAAP operating margin was ~45% in
Q2 against ~46% a year earlier, and the direction is down as long as products
outgrow licensing. Growth from here is volume-dependent, not leverage-driven.

### Cash conversion has softened

| Period | Operating cash flow | % of revenue |
|---|---:|---:|
| FY2025 | $360.0mm | 50.9% |
| TTM | $332.6mm | 44.0% |
| H1 2026 | $144.4mm | 37.3% |

Inventory rose ~$16mm in Q2 to support the Q3/Q4 ramp, which is a defensible
use of cash — but a 1,360bps decline in cash conversion versus FY2025 is worth
tracking, not waving through. It also matters because the DCF below is built
on cash flow, not on non-GAAP EPS.

---

## 5. Growth track record

| Year | Revenue | Growth |
|---|---:|---:|
| FY2023 | $461.1mm | |
| FY2024 | $556.6mm | +20.7% |
| FY2025 | $707.6mm | +27.1% |
| FY2026E (bottom-up) | ~$823mm | +16.3% |

FY23–25 revenue CAGR was 23.9%, driven by DDR5 share gains taking product
revenue up 41% in FY2025 alone. The bottom-up FY2026 estimate (H1 actual $388mm
+ Q3 guide $213mm + Q4 estimate $222mm assuming product +8% q/q and royalty
held at the guided level) lands at ~$823mm, modestly above the ~$805mm sell-side
consensus. Deceleration from 27% to ~16% is the base case, with the mix
shifting toward the lower-margin line as it happens.

---

## 6. Valuation

### Multiples at $91.03

| Metric | Value |
|---|---:|
| Market cap | $10,013mm |
| Net cash (no debt) | $825mm |
| Enterprise value | $9,188mm |
| P/E on TTM GAAP EPS $2.18 | 41.8× |
| P/E on FY26E non-GAAP EPS $2.95 | 30.9× |
| EV / TTM revenue | 12.2× |
| EV / FY26E revenue | 11.4× |
| EV / TTM FCF | 30.9× |
| FCF yield on EV | 3.2% |

### Scenario DCF

Two-stage FCF-to-firm, 10-year explicit horizon, 10.5% WACC, 3.0% terminal
growth, $297.6mm base FCF (TTM operating cash flow less ~$35mm assumed capex),
$825mm net cash added back, 110mm diluted shares.

| Explicit-horizon FCF growth | Value/share | vs $91.03 |
|---:|---:|---:|
| 5% | $50.45 | −45% |
| 8% | $60.96 | −33% |
| 10% | $69.40 | −24% |
| 12% | $79.18 | −13% |
| **15%** | **$96.80** | **+6%** |
| 18% | $118.67 | +30% |
| 20% | $136.05 | +49% |

Discount-rate sensitivity at 12% growth: $109.45 at 8.5% WACC, $79.18 at
10.5%, $61.96 at 12.5%. For a name with 80% realised volatility and a 1.36
beta, 10.5% is if anything generous.

### Reverse DCF — what the price already assumes

This is the most useful single number in the analysis.

| Share price | Implied 10y FCF growth | Same, charging SBC (~$62mm/yr) |
|---:|---:|---:|
| $174.10 (June high) | **23.6%** | 26.9% |
| $120.00 | 18.2% | 21.4% |
| **$91.03 (today)** | **14.1%** | **17.3%** |
| $75.00 | 11.2% | 14.4% |
| $67.15 (52w low) | 9.5% | 12.7% |

At the June peak the market required Rambus to compound free cash flow at
~24% for a decade — a rate the company has never sustained on cash flow, and
which implicitly assumed the DRAM supercycle would flow through to Rambus'
P&L. It does not. The repricing to $91 has taken the required growth down to
~14%, which is defensible but not conservative: it is roughly *equal* to the
FY2026 revenue growth estimate, with no allowance for the margin mix drag,
the royalty renewal cliff, or a cyclical DIMM-unit air pocket.

The SBC-adjusted column matters. Rambus adds back ~$15mm per quarter of stock
compensation in operating cash flow and excludes it from non-GAAP EPS, while
the share count creeps up despite a completed $467mm buyback (14.5mm shares
retired under the November 2020 authorisation). Charged properly, the price
requires **17.3%** compound growth. That is a demanding bar.

**Where I would want to own it:** the $67–80 band, where implied growth falls
to 9.5–11.2% and the licensing annuity plus net cash alone covers a large part
of the value. That is not a prediction the stock gets there — merely the level
at which the odds shift decisively.

---

## 7. Technical and volatility position

| | |
|---|---:|
| Last close (31 Jul 2026) | $91.03 |
| 52-week high (3 Jun 2026) | $174.10 (−47.7%) |
| 52-week low | $67.15 (+35.6%) |
| 50-day SMA | $124.88 (price −27.1%) |
| 200-day SMA | $109.11 (price −16.6%) |
| RSI(14) | 37.0 |
| ATR(14) | $8.83 (9.7% of price) |
| Bollinger(20,2) | $84.67 – $117.99 |

Price is below both moving averages despite the 50/200 pair still being in a
golden-cross configuration — the classic signature of a trend that has broken
but whose averages have not yet crossed back. RSI at 37 is weak without being
washed out.

**Volatility regime.** A GARCH(1,1) fit to three years of daily log returns
gives persistence of 0.909, conditional annualised volatility of **78.9%**
against a long-run 66.2% — the stock is currently 1.19× its own long-run
volatility, with a vol-shock half-life of ~7 trading days. The 95% daily VaR
is 8.7% and CVaR 11.4%. **A 9.7% daily ATR means a normal day moves this
position as much as a bad quarter moves most positions.** Size accordingly.

**Persistence.** Hurst exponent over five years is 0.539 (R² 0.994) — a random
walk, marginally trending. There is no statistical edge in trading the
direction here; the edge, if any, is in the valuation.

**Positioning.** Institutional ownership ~88.5%, short interest ~4.5% of
float and falling sharply. No crowded short to squeeze, and no obvious forced
seller.

---

## 8. Bull case

1. **Content per DIMM is the real growth engine, and it steps up in 2027.**
   MRDIMM uses a multiplexed RCD plus multiplexed data buffers — roughly double
   the Rambus silicon content per module versus a standard RDIMM. Management
   expects only a small Q4 2026 contribution with meaningful revenue in 2027 as
   CPU platforms ramp. **None of this is in the FY2026 numbers.** This is the
   genuine call option in the story and it is not priced.
2. **The oligopoly is durable.** Three-to-five-year qualification cycles and
   JEDEC co-development make share stable. Rambus exited 2025 at mid-40% DDR5
   share with no evidence of erosion.
3. **The companion-chip attach is widening the moat.** Selling the PMIC, SPD
   hub, temperature sensor and data buffer alongside the RCD raises dollar
   content per socket and makes displacement harder.
4. **Balance sheet optionality.** $825mm net cash on a $10bn cap, zero debt,
   and a licensing annuity contracted to 2029–2034 fund both R&D through a
   downturn and buybacks into weakness.
5. **Product revenue is accelerating, not decelerating.** $88.0mm → $99.2mm →
   ~$113mm implied across three quarters is the opposite of a cyclical peak.

## 9. Bear case and risks

1. **Valuation still requires mid-to-high-teens compounding for a decade.**
   14.1% implied on reported FCF, 17.3% charging SBC. Any stumble reprices
   the multiple hard, as June–July demonstrated.
2. **Structural margin dilution.** The growth line carries ~62% gross margin
   against ~96% for licensing. Mix moving from 48% to 53% product costs
   ~170bps of blended margin in a single quarter. Operating leverage runs
   backwards as the company succeeds.
3. **The royalty line is lumpy and does not grow.** Q2's $84.2mm was flattered
   by a true-up and is guided down 14.5% sequentially. Fixed-consideration
   agreements mean the licensing annuity is flat-to-declining in real terms
   between renewals.
4. **Renewal cliff at Micron, late 2029.** Roughly a third of revenue sits in
   agreements whose terms are confidential and whose renewals are binary.
   Rambus has renewed successfully every time — but a step-down in terms
   would hit the highest-margin dollars in the P&L.
5. **DRAM shortage is a unit headwind.** Capacity diverted to HBM is capacity
   not producing the mainstream DDR5 modules Rambus attaches to. HBM stacks
   carry no RCD content.
6. **Concentration.** A handful of module makers and three DRAM manufacturers
   represent most of the revenue base, on both the product and licensing side.
7. **Cash conversion deterioration.** 50.9% of revenue in FY2025 → 37.3% in
   H1 2026. Defensible as inventory build; a second quarter of it is not.
8. **Montage.** A well-capitalised, state-supported Chinese competitor at
   40–45% share with obvious incentives to price for share in a market where
   Rambus needs price to hold.
9. **Reflexive volatility.** 80% realised vol, 1.36 beta, 44% of variance
   idiosyncratic. This position will not behave.
10. **CFO transition.** Sumeet Gagneja is new in the seat. Not a red flag,
    but guidance conservatism is an unknown until a few more cycles pass.

---

## 10. Monitoring checklist

Re-run `scripts/rmbs_analysis.py` after each print and check, in order:

- [ ] **Product revenue sequential growth.** Below +8% q/q is the first real
      warning; the thesis requires the content ramp to keep compounding.
- [ ] **Blended gross margin.** Falling faster than the mix shift alone
      explains means ASP pressure — most likely from Montage.
- [ ] **Royalty run-rate.** Watch the level, not the quarter. A sustained base
      below ~$70mm signals the annuity is eroding between renewals.
- [ ] **Operating cash flow as % of revenue.** Back above 45% would confirm
      the H1 shortfall was inventory timing.
- [ ] **MRDIMM commentary.** Any pull-forward of the 2027 ramp into H1 2027 is
      the single most valuable piece of new information available.
- [ ] **Micron renewal news flow** from 2028 onward.
- [ ] **Reverse-DCF implied growth.** Rising back above ~18% means the market
      is re-pricing the supercycle narrative into the stock again — that was
      the June mistake.

---

## 11. Sources and reproducibility

Price and volume data: Yahoo Finance chart API, daily bars through
31 July 2026, cached under `~/.cache/qufin/rmbs/`. All risk, volatility,
technical and valuation figures are computed by `scripts/rmbs_analysis.py`
using `qufin.portfolio`, `qufin.timeseries`, `qufin.indicators` and
`qufin.fundamentals`.

Fundamental figures are Rambus' reported quarterly results (Q3 2025 through
Q2 2026) and company guidance, pinned as constants in the script so the
valuation is auditable against the filings rather than drifting with a vendor
feed. Where a release led with the now-retired "licensing billings" metric
rather than ASC 606 royalty revenue, royalty is derived as total revenue less
product and contract-and-other; product gross margin (~62%) is taken from
management's stated 60–65% long-term target and cross-checked against the Q2
gross-profit bridge, which reconciles to the reported $42.0mm cost of revenue.

Consensus revenue, EPS and price-target figures are third-party aggregates and
are the least reliable inputs here; they are used for context only and are not
load-bearing in the valuation.

> This is research, not investment advice. Figures are point-in-time as of the
> 31 July 2026 close and will not survive the next earnings report — re-run
> the script.
