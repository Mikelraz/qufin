"""
Quantitative investment analysis for Rambus Inc. (NASDAQ: RMBS).

Produces the numbers behind ``docs/research/rmbs_investment_analysis.md``:
price/risk statistics, a volatility and persistence read, a technical position
snapshot, and a fundamental valuation (multiples, scenario DCF, reverse DCF).

Data sourcing
-------------
Price history comes from the Yahoo chart endpoint over plain ``urllib`` rather
than ``qufin.data.vendors.yfinance``: the ``yfinance`` transport uses
``curl_cffi`` TLS impersonation, which cannot negotiate through an inspecting
HTTPS proxy. Responses are cached as JSON so a rerun is reproducible offline.

Fundamentals are hard-coded in :data:`QUARTERS` and :data:`TTM` from Rambus'
reported quarterly figures — the free statement APIs are not reachable from
this environment, and pinning the inputs makes the valuation auditable against
the filings rather than silently drifting with a vendor feed.

Usage::

    python scripts/rmbs_analysis.py
    python scripts/rmbs_analysis.py --price 95.00 --no-network
"""

from __future__ import annotations

import argparse
import json
import math
import os
import ssl
import sys
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from numpy.typing import NDArray

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from qufin.fundamentals import (  # noqa: E402
    FundamentalSnapshot,
    cagr,
    two_stage_dcf,
)
from qufin.indicators import atr, bollinger_bands, rsi, sma  # noqa: E402
from qufin.portfolio import (  # noqa: E402
    annualized_volatility,
    conditional_var,
    historical_var,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from qufin.timeseries import GARCH, hurst  # noqa: E402

TICKER: Final = "RMBS"
BENCHMARK: Final = "SOXX"
PEERS: Final = ("MU", "SNPS", "CDNS")
TRADING_DAYS: Final = 252
RISK_FREE: Final = 0.040

_CHART_URL: Final = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_UA: Final = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
)


@dataclass(slots=True, frozen=True)
class Quarter:
    """One reported quarter of the Rambus P&L, split by revenue type."""

    label: str
    product: float
    royalty: float
    contract_other: float
    gaap_eps: float
    operating_cash_flow: float

    @property
    def revenue(self) -> float:
        return self.product + self.royalty + self.contract_other


# Reported figures in $mm. Royalty for Q3'25/Q4'25/Q1'26 is total revenue less
# product and contract-and-other, because those releases led with the
# now-retired "licensing billings" metric instead of ASC 606 royalty revenue.
QUARTERS: Final[tuple[Quarter, ...]] = (
    Quarter("Q3 2025", 93.3, 65.0, 20.2, 0.44, 88.4),
    Quarter("Q4 2025", 96.8, 71.6, 21.8, 0.58, 99.8),
    Quarter("Q1 2026", 88.0, 69.6, 22.6, 0.55, 83.2),
    Quarter("Q2 2026", 99.2, 84.2, 24.0, 0.61, 61.2),
)

# Q3 2026 company guidance midpoints ($mm, and non-GAAP EPS).
GUIDE_Q3_REVENUE: Final = (210.0, 216.0)
GUIDE_Q3_ROYALTY: Final = (69.0, 75.0)
GUIDE_Q3_CONTRACT: Final = (25.0, 31.0)
GUIDE_Q3_EPS_NON_GAAP: Final = (0.75, 0.82)

# Sell-side consensus for FY2026 (revenue $mm, non-GAAP EPS).
CONSENSUS_FY26_REVENUE: Final = 805.0
CONSENSUS_FY26_EPS: Final = 2.95
CONSENSUS_TARGET: Final = 149.0

# Bottom-up Q4 2026 estimate ($mm): product continues the ramp at a decelerating
# +8% q/q, royalty holds the guided Q3 level, contract-and-other at the guide midpoint.
Q4_26_PRODUCT_QOQ: Final = 0.08

# Fiscal-year revenue for the growth track record ($mm).
FY_REVENUE: Final[dict[str, float]] = {
    "FY2023": 461.1,
    "FY2024": 556.6,
    "FY2025": 707.6,
}
FY25_OCF: Final = 360.0

# Balance-sheet and share-count inputs, $mm except shares ($mm of shares).
CASH_AND_SECURITIES: Final = 824.9
TOTAL_DEBT: Final = 0.0
DILUTED_SHARES: Final = 110.0
# Capex has run ~$30-35mm/yr; the TTM figure is not separately disclosed in the
# earnings releases, so the midpoint is used to bridge operating cash flow to FCF.
ASSUMED_CAPEX: Final = 35.0
# Stock-based compensation is a real cost of the equity claim even though it is
# added back in operating cash flow; Rambus excludes ~$15mm per quarter from its
# non-GAAP measures. Deducting it gives the owner-earnings view used alongside
# the headline DCF.
ANNUAL_SBC: Final = 62.0


@dataclass(slots=True, frozen=True)
class Bars:
    """Daily OHLCV for one symbol, aligned to ``qufin.data`` conventions."""

    symbol: str
    frame: pl.DataFrame

    @property
    def close(self) -> NDArray[np.float64]:
        return self.frame["close"].to_numpy()

    @property
    def log_returns(self) -> NDArray[np.float64]:
        c = self.close
        return np.diff(np.log(c))

    def tail_years(self, years: float) -> Bars:
        n = int(round(years * TRADING_DAYS))
        return Bars(self.symbol, self.frame.tail(n))


def _fetch_chart(symbol: str, cache_dir: Path, *, offline: bool) -> dict[str, object]:
    cache = cache_dir / f"chart_{symbol}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    if offline:
        raise FileNotFoundError(f"no cached bars for {symbol} at {cache} and --no-network set")

    url = f"{_CHART_URL.format(symbol=symbol)}?range=5y&interval=1d&events=div%2Csplit"
    request = urllib.request.Request(url, headers={"User-Agent": _UA})
    # The agent proxy re-signs TLS; honour its CA bundle when one is configured.
    ca_bundle = os.environ.get("CURL_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
    context = ssl.create_default_context(cafile=ca_bundle) if ca_bundle else None
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        payload = json.loads(response.read().decode("utf-8"))

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_bars(symbol: str, cache_dir: Path, *, offline: bool) -> Bars:
    """Daily bars for ``symbol`` as a ``BAR_SCHEMA``-shaped polars frame."""
    payload = _fetch_chart(symbol, cache_dir, offline=offline)
    result = payload["chart"]["result"][0]  # type: ignore[index,call-overload]
    quote = result["indicators"]["quote"][0]

    frame = pl.DataFrame(
        {
            "timestamp": [datetime.fromtimestamp(t, UTC) for t in result["timestamp"]],
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote["volume"],
        }
    ).drop_nulls()
    return Bars(symbol, frame.cast({"volume": pl.Float64}))


def _fmt(value: float, width: int = 10, places: int = 2) -> str:
    return f"{value:>{width},.{places}f}"


def _pct(value: float, width: int = 9) -> str:
    return f"{value * 100:>{width - 1},.1f}%"


def _header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def report_price_action(bars: Bars) -> float:
    """Print the price/return track record and return the latest close."""
    _header(f"1. PRICE ACTION — {bars.symbol}")

    frame = bars.frame
    close = bars.close
    last = float(close[-1])
    last_date = frame["timestamp"][-1].date()

    year = bars.tail_years(1.0)
    high_52w = float(year.frame["high"].max())
    low_52w = float(year.frame["low"].min())

    print(f"  Last close ({last_date})      {_fmt(last)}")
    print(f"  52-week high                  {_fmt(high_52w)}   ({_pct(last / high_52w - 1)} below)")
    print(
        f"  52-week low                   {_fmt(low_52w)}   ({_pct(last / low_52w - 1)} from low)"
    )

    for label, years in (("1-year", 1.0), ("3-year", 3.0), ("5-year", 5.0)):
        window = bars.tail_years(years)
        first = float(window.close[0])
        total = last / first - 1.0
        annual = cagr(first, last, min(years, len(window.close) / TRADING_DAYS))
        print(f"  {label:<8} total {_pct(total)}   annualised {_pct(annual)}")

    return last


def report_risk(bars: Bars, benchmark: Bars) -> None:
    """Print risk statistics and the beta/correlation profile versus the benchmark."""
    _header(f"2. RISK PROFILE — {bars.symbol} vs {benchmark.symbol}")

    for label, years in (("1-year", 1.0), ("3-year", 3.0), ("5-year", 5.0)):
        returns = np.expm1(bars.tail_years(years).log_returns)
        print(
            f"  {label:<8} vol {_pct(annualized_volatility(returns, TRADING_DAYS))}"
            f"   Sharpe {_fmt(sharpe_ratio(returns, RISK_FREE, TRADING_DAYS), 6)}"
            f"   Sortino {_fmt(sortino_ratio(returns, RISK_FREE, TRADING_DAYS), 6)}"
            f"   maxDD {_pct(-max_drawdown(returns))}"
        )

    daily = np.expm1(bars.tail_years(1.0).log_returns)
    print(f"\n  1-year daily VaR(95%)         {_pct(-historical_var(daily))}")
    print(f"  1-year daily CVaR(95%)        {_pct(-conditional_var(daily))}")

    joined = bars.frame.join(benchmark.frame, on="timestamp", how="inner", suffix="_bmk")
    stock = np.diff(np.log(joined["close"].to_numpy()))
    index = np.diff(np.log(joined["close_bmk"].to_numpy()))
    window = min(len(stock), TRADING_DAYS)
    stock, index = stock[-window:], index[-window:]

    beta = float(np.cov(stock, index)[0, 1] / np.var(index, ddof=1))
    corr = float(np.corrcoef(stock, index)[0, 1])
    down = index < 0.0
    down_beta = float(np.cov(stock[down], index[down])[0, 1] / np.var(index[down], ddof=1))

    print(f"\n  Beta vs {benchmark.symbol} (1y)             {_fmt(beta, 8)}")
    print(f"  Downside beta vs {benchmark.symbol} (1y)    {_fmt(down_beta, 8)}")
    print(f"  Correlation vs {benchmark.symbol} (1y)      {_fmt(corr, 8)}")
    print(f"  Idiosyncratic share of var    {_pct(1.0 - corr**2)}")


def report_peers(bars: Bars, benchmark: Bars, peers: dict[str, Bars]) -> None:
    """Compare 1-year return, volatility and index sensitivity across the peer set."""
    _header("3. PEER AND BENCHMARK CONTEXT (1 year)")

    print(f"    {'symbol':<8}{'return':>10}{'vol':>10}{'maxDD':>10}{'beta':>8}{'corr':>8}")
    for symbol, peer in {bars.symbol: bars, benchmark.symbol: benchmark, **peers}.items():
        window = peer.tail_years(1.0)
        simple = np.expm1(window.log_returns)
        total = float(window.close[-1] / window.close[0] - 1.0)

        joined = peer.frame.join(benchmark.frame, on="timestamp", how="inner", suffix="_bmk")
        asset = np.diff(np.log(joined["close"].to_numpy()))[-TRADING_DAYS:]
        index = np.diff(np.log(joined["close_bmk"].to_numpy()))[-TRADING_DAYS:]
        beta = float(np.cov(asset, index)[0, 1] / np.var(index, ddof=1))
        corr = float(np.corrcoef(asset, index)[0, 1])

        print(
            f"    {symbol:<8}{total * 100:>9,.1f}%"
            f"{annualized_volatility(simple, TRADING_DAYS) * 100:>9,.1f}%"
            f"{-max_drawdown(simple) * 100:>9,.1f}%{beta:>8,.2f}{corr:>8,.2f}"
        )


def report_volatility(bars: Bars) -> None:
    """Fit GARCH(1,1) and a Hurst exponent to characterise the current vol regime."""
    _header("4. VOLATILITY REGIME AND RETURN PERSISTENCE")

    returns = bars.tail_years(3.0).log_returns
    fit = GARCH(1, 1).fit(returns)
    conditional = math.sqrt(float(fit.sigma2[-1]) * TRADING_DAYS)
    unconditional = math.sqrt(fit.unconditional_var * TRADING_DAYS)

    print(f"  GARCH(1,1) persistence        {_fmt(fit.persistence, 8, 4)}")
    print(f"  Conditional annualised vol    {_pct(conditional)}")
    print(f"  Unconditional (long-run) vol  {_pct(unconditional)}")
    print(f"  Conditional / long-run        {_fmt(conditional / unconditional, 8)}x")

    # Half-life of a vol shock: how many days until an excess decays by half.
    half_life = math.log(0.5) / math.log(fit.persistence) if fit.persistence < 1.0 else math.inf
    print(f"  Vol-shock half-life (days)    {_fmt(half_life, 8, 1)}")

    h = hurst(bars.tail_years(5.0).log_returns)
    print(f"\n  Hurst exponent (5y, R/S)      {_fmt(h.exponent, 8, 3)}  (R² {h.r_squared:.3f})")
    match h.exponent:
        case e if e > 0.55:
            regime = "trending"
        case e if e < 0.45:
            regime = "mean-reverting"
        case _:
            regime = "random walk"
    print(f"  Interpretation                {regime:>8}")


def report_technicals(bars: Bars, last: float) -> None:
    """Print the trend/mean-reversion position from the standard indicator set."""
    _header("5. TECHNICAL POSITION")

    close = bars.close
    high = bars.frame["high"].to_numpy()
    low = bars.frame["low"].to_numpy()

    sma50 = sma(close, 50)[-1]
    sma200 = sma(close, 200)[-1]
    rsi14 = rsi(close, 14)[-1]
    atr14 = atr(high, low, close, 14)[-1]
    bands = bollinger_bands(close, 20, 2.0)

    print(f"  50-day SMA                    {_fmt(sma50)}   ({_pct(last / sma50 - 1)} vs price)")
    print(f"  200-day SMA                   {_fmt(sma200)}   ({_pct(last / sma200 - 1)} vs price)")
    print(f"  RSI(14)                       {_fmt(rsi14, 8, 1)}")
    print(f"  ATR(14)                       {_fmt(atr14, 8)}   ({_pct(atr14 / last)} of price)")
    print(
        f"  Bollinger(20,2) upper/lower   {_fmt(bands.upper[-1], 8)} / {_fmt(bands.lower[-1], 8)}"
    )

    trend = "golden cross (50>200)" if sma50 > sma200 else "death cross (50<200)"
    print(f"  Trend structure               {trend}")


def build_snapshot(price: float) -> FundamentalSnapshot:
    """Trailing-twelve-month snapshot assembled from the four reported quarters."""
    revenue = sum(q.revenue for q in QUARTERS)
    ocf = sum(q.operating_cash_flow for q in QUARTERS)
    return FundamentalSnapshot(
        revenue=revenue * 1e6,
        net_income=sum(q.gaap_eps for q in QUARTERS) * DILUTED_SHARES * 1e6,
        cash=CASH_AND_SECURITIES * 1e6,
        total_debt=TOTAL_DEBT * 1e6,
        operating_cash_flow=ocf * 1e6,
        capex=-ASSUMED_CAPEX * 1e6,
        free_cash_flow=(ocf - ASSUMED_CAPEX) * 1e6,
        price=price,
        shares_outstanding=DILUTED_SHARES * 1e6,
        ticker=TICKER,
        period="TTM",
    )


def report_fundamentals(snapshot: FundamentalSnapshot, price: float) -> None:
    """Print the revenue mix, growth track record, and the multiples paid at ``price``."""
    _header("6. FUNDAMENTALS AND MULTIPLES")

    print("  Revenue mix ($mm)")
    print(
        f"    {'quarter':<10}{'product':>10}{'royalty':>10}{'other':>9}{'total':>10}{'prod %':>9}"
    )
    for q in QUARTERS:
        print(
            f"    {q.label:<10}{q.product:>10,.1f}{q.royalty:>10,.1f}"
            f"{q.contract_other:>9,.1f}{q.revenue:>10,.1f}{q.product / q.revenue * 100:>8,.0f}%"
        )

    ttm_revenue = snapshot.revenue / 1e6
    print(
        f"    {'TTM':<10}{sum(q.product for q in QUARTERS):>10,.1f}"
        f"{sum(q.royalty for q in QUARTERS):>10,.1f}"
        f"{sum(q.contract_other for q in QUARTERS):>9,.1f}{ttm_revenue:>10,.1f}"
    )

    years = list(FY_REVENUE)
    first_fy, last_fy = FY_REVENUE[years[0]], FY_REVENUE[years[-1]]
    print("\n  Fiscal-year revenue growth")
    for prev, curr in zip(years, years[1:], strict=False):
        growth = FY_REVENUE[curr] / FY_REVENUE[prev] - 1.0
        print(f"    {curr:<10}{FY_REVENUE[curr]:>10,.1f}   {_pct(growth)}")
    print(f"    {'FY23-25':<10}{'CAGR':>10}   {_pct(cagr(first_fy, last_fy, len(years) - 1))}")

    ttm_ocf = snapshot.operating_cash_flow / 1e6
    print("\n  Cash conversion")
    print(
        f"    TTM operating cash flow   {_fmt(ttm_ocf)} mm  ({_pct(ttm_ocf / ttm_revenue)} of rev)"
    )
    h1_ocf = QUARTERS[2].operating_cash_flow + QUARTERS[3].operating_cash_flow
    h1_revenue = QUARTERS[2].revenue + QUARTERS[3].revenue
    print(f"    H1 2026 op. cash flow     {_fmt(h1_ocf)} mm  ({_pct(h1_ocf / h1_revenue)} of rev)")
    print(f"    FY2025 op. cash flow      {_fmt(FY25_OCF)} mm  ({_pct(FY25_OCF / last_fy)} of rev)")

    market_cap = snapshot.market_capitalisation() / 1e6
    ev = snapshot.ev() / 1e6
    ttm_eps = sum(q.gaap_eps for q in QUARTERS)
    fcf = snapshot.free_cash_flow / 1e6

    print("\n  Valuation at $" + f"{price:,.2f}")
    print(f"    Market cap                  {_fmt(market_cap)} mm")
    print(f"    Net cash                    {_fmt(CASH_AND_SECURITIES - TOTAL_DEBT)} mm")
    print(f"    Enterprise value            {_fmt(ev)} mm")
    print(f"    P/E on TTM GAAP EPS ${ttm_eps:.2f}   {_fmt(price / ttm_eps, 8)}x")
    print(
        f"    P/E on FY26E EPS ${CONSENSUS_FY26_EPS:.2f}     {_fmt(price / CONSENSUS_FY26_EPS, 8)}x"
    )
    print(f"    EV / TTM revenue            {_fmt(ev / ttm_revenue, 8)}x")
    print(f"    EV / FY26E revenue          {_fmt(ev / CONSENSUS_FY26_REVENUE, 8)}x")
    print(f"    EV / TTM FCF                {_fmt(ev / fcf, 8)}x")
    print(f"    FCF yield on EV             {_pct(fcf / ev)}")


def _dcf_price(
    growth: float, *, discount: float, terminal: float, years: int, fcf0: float
) -> float:
    valuation = two_stage_dcf(
        fcf0=fcf0,
        high_growth=growth,
        high_years=years,
        terminal_growth=terminal,
        discount_rate=discount,
        net_debt=(TOTAL_DEBT - CASH_AND_SECURITIES) * 1e6,
        shares_outstanding=DILUTED_SHARES * 1e6,
    )
    return valuation.value_per_share


def _implied_growth(
    price: float, *, discount: float, terminal: float, years: int, fcf0: float
) -> float:
    """Bisect for the explicit-horizon growth rate that makes the DCF equal ``price``."""
    lo, hi = -0.10, 0.60
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _dcf_price(mid, discount=discount, terminal=terminal, years=years, fcf0=fcf0) < price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def report_valuation(snapshot: FundamentalSnapshot, price: float) -> None:
    """Print the scenario DCF grid and the growth the market is currently discounting."""
    _header("7. DISCOUNTED CASH FLOW")

    fcf0 = snapshot.free_cash_flow
    print(f"  Base free cash flow (TTM)     {_fmt(fcf0 / 1e6)} mm")
    print(f"  Net cash added back           {_fmt(CASH_AND_SECURITIES - TOTAL_DEBT)} mm")
    print(f"  Diluted shares                {_fmt(DILUTED_SHARES)} mm")

    discount = 0.105
    terminal = 0.030
    years = 10

    print(f"\n  10-year explicit horizon, WACC {discount:.1%}, terminal growth {terminal:.1%}")
    print(f"    {'growth':>8}{'value/share':>14}{'vs price':>12}")
    for growth in (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
        value = _dcf_price(growth, discount=discount, terminal=terminal, years=years, fcf0=fcf0)
        print(f"    {growth:>7.0%}{value:>14,.2f}{value / price - 1:>11.0%}")

    print(f"\n  Sensitivity of value/share to WACC (growth 12%, terminal {terminal:.1%})")
    print(f"    {'WACC':>8}{'value/share':>14}{'vs price':>12}")
    for wacc_i in (0.085, 0.095, 0.105, 0.115, 0.125):
        value = _dcf_price(0.12, discount=wacc_i, terminal=terminal, years=years, fcf0=fcf0)
        print(f"    {wacc_i:>7.1%}{value:>14,.2f}{value / price - 1:>11.0%}")

    print("\n  Reverse DCF — 10-year FCF growth the price already discounts")
    print(f"    {'base FCF':>26}{'implied growth':>17}{'year-10 FCF':>14}")
    for label, base in (
        ("reported FCF", fcf0),
        (f"less SBC (${ANNUAL_SBC:,.0f}mm)", fcf0 - ANNUAL_SBC * 1e6),
    ):
        implied = _implied_growth(
            price, discount=discount, terminal=terminal, years=years, fcf0=base
        )
        year10 = base / 1e6 * (1 + implied) ** years
        print(f"    {label:>26}{implied:>16.1%}{year10:>14,.0f}")


def report_guidance(price: float) -> None:
    """Print the Q3 2026 guide, the implied product line, and consensus context."""
    _header("8. GUIDANCE AND CONSENSUS")

    rev_mid = sum(GUIDE_Q3_REVENUE) / 2
    roy_mid = sum(GUIDE_Q3_ROYALTY) / 2
    con_mid = sum(GUIDE_Q3_CONTRACT) / 2
    product_mid = rev_mid - roy_mid - con_mid
    q2 = QUARTERS[-1]

    print(
        f"  Q3 2026 revenue guide      {GUIDE_Q3_REVENUE[0]:,.0f} - {GUIDE_Q3_REVENUE[1]:,.0f} mm"
        f"   (mid {rev_mid:,.0f}, {rev_mid / q2.revenue - 1:+.1%} q/q)"
    )
    print(
        f"  Q3 2026 royalty guide      {GUIDE_Q3_ROYALTY[0]:,.0f} - {GUIDE_Q3_ROYALTY[1]:,.0f} mm"
        f"   (mid {roy_mid:,.0f}, {roy_mid / q2.royalty - 1:+.1%} q/q)"
    )
    print(
        f"  Q3 2026 implied product       {product_mid:,.0f} mm"
        f"                 ({product_mid / q2.product - 1:+.1%} q/q)"
    )
    eps_lo, eps_hi = GUIDE_Q3_EPS_NON_GAAP
    print(f"  Q3 2026 non-GAAP EPS       ${eps_lo:.2f} - ${eps_hi:.2f}")

    h1 = QUARTERS[2].revenue + QUARTERS[3].revenue
    q4 = product_mid * (1 + Q4_26_PRODUCT_QOQ) + roy_mid + con_mid
    bottom_up = h1 + rev_mid + q4

    print(
        f"\n  FY2026 bottom-up revenue      {bottom_up:,.0f} mm"
        f"   ({bottom_up / FY_REVENUE['FY2025'] - 1:+.1%} y/y)"
    )
    print(f"    H1 actual / Q3 guide / Q4 est {h1:,.0f} / {rev_mid:,.0f} / {q4:,.0f} mm")
    print(
        f"  FY2026 consensus revenue      {CONSENSUS_FY26_REVENUE:,.0f} mm"
        f"   ({CONSENSUS_FY26_REVENUE / FY_REVENUE['FY2025'] - 1:+.1%} y/y)"
    )
    print(f"  FY2026 consensus non-GAAP EPS ${CONSENSUS_FY26_EPS:.2f}")
    print(
        f"  Consensus price target        ${CONSENSUS_TARGET:,.2f}"
        f"   ({CONSENSUS_TARGET / price - 1:+.0%} vs price)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative analysis of Rambus (RMBS).")
    parser.add_argument("--cache-dir", type=Path, default=Path("~/.cache/qufin/rmbs").expanduser())
    parser.add_argument("--price", type=float, default=None, help="override the latest close")
    parser.add_argument("--no-network", action="store_true", help="use cached bars only")
    args = parser.parse_args()

    bars = load_bars(TICKER, args.cache_dir, offline=args.no_network)
    benchmark = load_bars(BENCHMARK, args.cache_dir, offline=args.no_network)
    peers = {s: load_bars(s, args.cache_dir, offline=args.no_network) for s in PEERS}

    last = report_price_action(bars)
    price = args.price if args.price is not None else last

    report_risk(bars, benchmark)
    report_peers(bars, benchmark, peers)
    report_volatility(bars)
    report_technicals(bars, last)

    snapshot = build_snapshot(price)
    report_fundamentals(snapshot, price)
    report_valuation(snapshot, price)
    report_guidance(price)

    print("\n" + "=" * 78)
    print("Figures are point-in-time; re-run after each quarterly report.")
    print("=" * 78)


if __name__ == "__main__":
    main()
