# Scorecard: candidate (2d64ba4c), 2013-01-01 to 2025-12-31

Run 20261010T031406532878Z_2d64ba4c, data dab49d3cbd323c16, cost model 4, risk-free 6.5%, as of 2026-12-15T17:09 UTC. The recorded run is the registry's configuration; the paper and live books add the deployment's drawdown overlay (E2).

## Pass rules (fixed before the data was read)

| Rule | Target | Value | Verdict |
|---|---|---|---|
| net Sharpe | > 1.2 | 1.16 | FAIL |
| max drawdown | >= -0.3 | -23.6% | PASS |
| Calmar | >= 1.0 | 0.93 | FAIL |
| deflated Sharpe | >= 0.95 | 0.94 | FAIL |
| walk-forward OOS Sharpe | >= 1.2 | 1.24 | PASS |

## Return and risk

| Metric | Value |
|---|---|
| CAGR | 21.9% |
| Sharpe (excess) | 1.16 |
| Sortino | 1.61 |
| Information ratio vs NIFTY 50 TRI | 0.43 |
| Active return vs NIFTY 50 TRI | 6.6% |
| Tracking error vs NIFTY 50 TRI | 15.3% |
| Calmar | 0.93 |
| Max drawdown | -23.6% |
| Volatility | 12.5% |
| CVaR 95% (daily) | -1.90% |
| CVaR 99% (daily) | -3.12% |
| Worst day | -6.6% |
| Worst month | -9.7% |
| Skew | -0.87 |
| Kurtosis (excess) | 5.61 |
| Beta to NIFTY 50 TRI | 0.35 |
| Beta on NIFTY down days | 0.37 |
| Market alpha (annual, t) | 11.7% (t 3.4) |

**Drawdowns** (151 periods): the longest under water ran 2018-01-15 to 2020-07-27, 924 days, -17.8% deep; 87.1% of days under water; none open at the end.

| Peak | Trough | Recovered | Depth | Days |
|---|---|---|---|---|
| 2015-04-08 | 2016-01-29 | 2017-04-20 | -23.6% | 743 |
| 2018-01-15 | 2019-08-01 | 2020-07-27 | -17.8% | 924 |
| 2022-04-11 | 2023-03-13 | 2023-06-13 | -11.4% | 428 |
| 2013-01-03 | 2013-04-05 | 2013-12-19 | -10.9% | 350 |
| 2024-09-27 | 2024-11-14 | 2025-05-22 | -10.1% | 237 |

**Across NIFTY 50 TRI's deepest drawdowns** (descriptive: the fall is peak to trough, the recovery trough to the TRI's recovery or the end)

| TRI peak | Trough | Recovered | TRI fall | Book fall | TRI recovery | Book recovery |
|---|---|---|---|---|---|---|
| 2020-01-14 | 2020-03-23 | 2020-11-06 | -38.3% | -6.5% | 62.4% | 33.1% |
| 2015-03-03 | 2016-02-25 | 2016-08-31 | -21.4% | -16.5% | 27.5% | 17.3% |
| 2021-10-18 | 2022-06-17 | 2022-11-11 | -16.4% | -5.7% | 20.7% | -2.2% |
| 2024-09-26 | 2025-03-04 | 2025-10-23 | -15.4% | -3.6% | 18.3% | 20.4% |
| 2018-08-28 | 2018-10-26 | 2019-04-02 | -14.4% | -7.0% | 17.2% | -6.5% |

## Attribution: style factors and the alpha left

| Factor | Beta | t (HAC) | Return explained per year |
|---|---|---|---|
| size | 0.04 | 1.3 | 0.1% |
| momentum | 0.31 | 13.6 | 3.5% |
| low_vol | -0.24 | -10.3 | -1.3% |
| market | 0.26 | 5.7 | 2.0% |
| **alpha** | 10.6% per year | 3.3 | 71% of the excess return |

R² 0.38 over 3198 days. Factors are built from the store, point in time: size is a liquidity proxy (traded value), value is not available: the store holds no fundamentals (book value, earnings).

## Alpha decay

Rank IC of the combined forecast against forward returns (universe members, every 21 sessions):

| Horizon (sessions) | 5 | 21 | 63 | 126 | 252 |
|---|---|---|---|---|---|
| mean IC | 0.032 | 0.048 | 0.074 | 0.088 | 0.088 |
| t-stat | 2.4 | 3.2 | 4.9 | 5.9 | 6.1 |

| Year | Alpha vs NIFTY 50 TRI | t | Beta |
|---|---|---|---|
| 2013 | -5.3% | -0.6 | 0.12 |
| 2014 | 38.2% | 2.6 | 0.70 |
| 2015 | -3.9% | -0.3 | 0.73 |
| 2016 | -2.6% | -0.2 | 0.29 |
| 2017 | 13.6% | 1.2 | 0.97 |
| 2018 | -17.0% | -2.3 | 0.21 |
| 2019 | -4.1% | -0.6 | 0.22 |
| 2020 | 21.3% | 1.6 | 0.12 |
| 2021 | 51.0% | 3.1 | 0.68 |
| 2022 | -11.4% | -1.2 | 0.25 |
| 2023 | 15.2% | 1.9 | 0.59 |
| 2024 | 11.2% | 1.0 | 0.70 |
| 2025 | 22.0% | 2.6 | 0.28 |

Alpha trend 1.1% per year (p 0.50); first half mean 3.8%, second half 15.0%.

| Holding period | Round trips | Mean P&L | Hit rate |
|---|---|---|---|
| <=21d | 747 | Rs -2,051 | 22% |
| 22-63d | 762 | Rs -442 | 38% |
| 64-126d | 302 | Rs 10,040 | 83% |
| 127-252d | 87 | Rs 23,918 | 93% |
| >252d | 8 | Rs 1.0 L | 100% |

## Trading

| Metric | Value |
|---|---|
| Turnover (one-way, per year) | 6.7x |
| Cost drag (modelled, per year) | 2.7% = impact 1.3% + statutory 1.4% |
| Round trips | 1906 (median holding 29 days) |
| Hit rate | 41.7% |
| Win/loss ratio (avg win / avg loss) | 2.65 |
| Profit factor | 1.89 |
| Average P&L per round trip | Rs 2,124 (13 bp of equity) |
| Largest win / loss | Rs 2.5 L / Rs -46,298 |
| Participation (order / median traded value) | median 0.01%, p95 0.07%; 1 of 6,466 fills cut by the 5% cap, 249 buys scaled down for cash |
| Modelled impact | 9.8 bp of traded value |

## Capacity

Fills of 2023-12-21 to 2025-12-30 (1027) re-sized to each capital; gross edge 16.7% per year (net excess CAGR plus modelled impact).

| Capital | Impact drag per year | Edge left | Fills over the 5% cap | Traded value over it |
|---|---|---|---|---|
| Rs 6.0 L | 0.43% | 16.3% | 0.0% | 0.0% |
| Rs 12.0 L | 0.48% | 16.2% | 0.0% | 0.0% |
| Rs 21.0 L | 0.54% | 16.2% | 0.0% | 0.0% |
| Rs 30.0 L | 0.58% | 16.1% | 0.0% | 0.0% |
| Rs 50.0 L | 0.66% | 16.0% | 0.0% | 0.0% |
| Rs 1.00 cr | 0.80% | 15.9% | 0.0% | 0.0% |
| Rs 2.00 cr | 1.01% | 15.7% | 0.0% | 0.0% |
| Rs 5.00 cr | 1.41% | 15.3% | 0.0% | 0.0% |
| Rs 10.00 cr | 1.86% | 14.8% | 0.4% | 3.0% |

**Impact eats half the edge at Rs 270.89 cr**, where 25.3% of fills (47.4% of traded value) would exceed the participation cap. The engine would cap fills over the participation limit rather than pay the impact shown; the capped share says how much of the book would then go untraded.

The cap binds first on SILVERBEES (sleeve) at Rs 6.48 cr, GOLDBEES (sleeve) at Rs 6.97 cr, HSCL at Rs 37.77 cr, ACUTAAS at Rs 42.16 cr, ASTERDM at Rs 44.52 cr; the first core stock is HSCL at Rs 37.77 cr; 5%, 25%, 50% of traded value is over it at Rs 15.48 cr, Rs 117.69 cr, Rs 299.84 cr.

## Robustness

**Walk-forward OOS** (2017-01-02 to 2025-12-31, 9 folds over 32 grid points of the configuration family, base bd79bf28; data/nse_engine/wf_oos_returns_r12a5.csv): Sharpe 1.24, CAGR 23.1%, MaxDD -22.1%, Calmar 1.04; mean IS 0.95 vs OOS 1.01 per fold (OOS/IS 1.30), 3 negative OOS years; Sharpe standard error 0.39, PSR(1.2) 0.538, MinTRL vs 0 596 sessions (2.4 years); reported, not a pass rule.

**Hypothesis test, walk-forward OOS** (HT1): mean excess return +15.4% a year, t +3.30 (Newey-West; i.i.d. +3.68), p 0.001 two-sided; 95% interval +6.2% to +24.5% a year (excludes zero); Sharpe 1.24 over 8.9 years (t ~ Sharpe x sqrt(years) = +3.68; t = 2 needs 2.6 years at this Sharpe); halves +17.7% vs +13.1% a year (p 0.58 that they differ by chance).

**Overfitting** over 61 recorded configurations (data dab49d3cbd323c16, cost model 4): deflated Sharpe 0.941 (widened for autocorrelation, kappa 1.30; i.i.d. 0.963; annual Sharpe 1.16 vs the expected best of 0.64 from 61 trials; clustered 1.000), PBO 29.2%, probability of an OOS loss 0.7%; Sharpe standard error 0.33, PSR(1.2) 0.449, MinTRL vs 0 709 sessions (2.8 years); reported, not a pass rule.

**Hypothesis test, backtest** (HT1): mean excess return +14.4% a year, t +3.64 (Newey-West; i.i.d. +4.14), p 0.000 two-sided; 95% interval +6.6% to +22.2% a year (excludes zero); Sharpe 1.16 over 12.8 years (t ~ Sharpe x sqrt(years) = +4.14; t = 2 needs 3.0 years at this Sharpe); 61 configurations tested: about 3 pass at 5% by luck, Bonferroni p 0.009; before costs t +4.32 (costs 2.7% a year); halves +7.5% vs +21.3% a year (p 0.05 that they differ by chance). A p-value is not the chance the strategy works; it assumes the past repeats.

**Parameter sensitivity**: 5 recorded one-setting neighbours (Sharpe change -0.04 to 0.03); fragile settings (|change| > 0.10): none.

| Setting | From | To | Sharpe | Change | CAGR change |
|---|---|---|---|---|---|
| portfolio.no_trade_buffer | 0.25 | 0.5 | 1.12 | -0.04 | -1.0% |
| sleeves.trend_confirm_days | 1 | 3 | 1.12 | -0.04 | -0.2% |
| regime.scale_neutral | 0.6 | 1.0 | 1.14 | -0.02 | 0.8% |
| universe.price_filter_unadjusted | True | False | 1.15 | -0.01 | -0.1% |
| portfolio.exit_rank | 40 | 60 | 1.19 | 0.03 | 0.7% |

**Regime stability by NIFTY 50 trend** (the regime known at the previous close)

| Regime | Days | Annual return | Sharpe | Up days | Worst day |
|---|---|---|---|---|---|
| bear | 19% | 7.0% | 0.04 | 53% | -6.6% |
| bull | 67% | 28.6% | 1.74 | 60% | -6.2% |
| sideways | 15% | 3.4% | -0.26 | 54% | -4.1% |

**Regime stability by India VIX** (the regime known at the previous close)

| Regime | Days | Annual return | Sharpe | Up days | Worst day |
|---|---|---|---|---|---|
| calm | 94% | 21.2% | 1.18 | 58% | -6.6% |
| elevated | 6% | 16.2% | 0.79 | 58% | -3.1% |

**Against the market average** (every member of the book's universe in equal weight, before costs; the walk-forward record, 2017-01-02 to 2025-12-31)

| | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Book | 23.1% | 1.24 | -22.1% |
| Market average | 16.6% | 0.57 | -54.3% |
| NIFTY 50 TRI | 15.2% | 0.56 | -38.3% |

| Year | Book | Market average | NIFTY 50 TRI |
|---|---|---|---|
| 2017 | 49.3% | 49.9% | 30.3% |
| 2018 | -12.3% | -18.9% | 4.6% |
| 2019 | 5.7% | -5.5% | 13.5% |
| 2020 | 28.1% | 25.3% | 16.1% |
| 2021 | 91.3% | 45.2% | 25.6% |
| 2022 | -5.8% | 0.9% | 5.7% |
| 2023 | 29.4% | 46.8% | 21.3% |
| 2024 | 21.9% | 22.5% | 10.1% |
| 2025 | 28.3% | 5.3% | 11.9% |

**Through NIFTY 50's crashes** (falls of 15% or more, peak close to trough close; the walk-forward record)

| Peak | Trough | NIFTY 50 | Book | Book's deepest drawdown |
|---|---|---|---|---|
| 2020-01-14 | 2020-03-23 | -38.4% | -10.9% | -16.1% |
| 2021-10-18 | 2022-06-17 | -17.2% | -5.9% | -8.2% |
| 2024-09-26 | 2025-03-04 (open) | -15.8% | -7.9% | -11.1% |

## Correlation of daily returns

| Series | Daily | Monthly | Days |
|---|---|---|---|
| book:deployed | 0.97 | 0.97 | 3220 |
| book:e4 | 0.95 | 0.95 | 3220 |
| options:O2-A1 SD call spread, 15 days | -0.01 | -0.12 | 3218 |
| options:O2-A2 SD call spread, 4 days | -0.04 | -0.07 | 3218 |
| options:O2-B max-pain call spread | -0.07 | -0.06 | 3218 |
| options:O3-X1 PCR bands (PyPatel) | -0.05 | -0.19 | 3218 |
| options:O3-X2 TRIN bands (PyPatel) | -0.03 | 0.01 | 3218 |
| options:O3-X3 India VIX >= 22 (PyPatel) | 0.15 | 0.23 | 3218 |
| options:O3-X4 55-day breakout (PyPatel) | 0.19 | 0.19 | 3218 |
| options:O4-Y1 option-expiry week (awesome-systematic-trading) | 0.19 | 0.34 | 3218 |
| options:O4-Y2 volatility risk premium (awesome-systematic-trading) | 0.39 | 0.44 | 3218 |
| options:O4-Y3 overnight with sentiment (awesome-systematic-trading) | 0.14 | 0.23 | 3208 |
| options:O5-A trend-side credit spread (Cordier & Gross) | 0.17 | 0.13 | 3218 |
| options:O5-B trend-side naked short (Cordier & Gross) | 0.32 | 0.26 | 3218 |
| options:O6-A long at-the-forward calendar (Natenberg) | 0.04 | -0.06 | 3218 |
| options:O6-B conditional short iron butterfly (Natenberg) | -0.02 | 0.07 | 3218 |
| options:O7-A regime debit sleeve, no adjustments (Jabbour & Budwick) | 0.16 | 0.20 | 3218 |
| options:O7-B regime debit sleeve with the book's adjustments (Jabbour & Budwick) | 0.14 | 0.23 | 3218 |
| options:O8-A post-spike term-structure calendar straddle (Ursone) | 0.05 | -0.05 | 3218 |
| options:GAM1B NIFTY iron condor, every month | 0.16 | 0.11 | 3218 |
| options:GAM1B NIFTY iron condor, gamma-timed | 0.13 | 0.10 | 3218 |
| etf:GOLDBEES | 0.26 | 0.08 | 3220 |
| etf:SILVERBEES | 0.48 | 0.36 | 967 |
| index:NIFTY50_TRI | 0.45 | 0.49 | 3220 |

## Live: implementation shortfall, slippage, tracking error (paper book)

54 paper sessions; G4 verdict **PASS**.

| Check | Value | Status | Limits |
|---|---|---|---|
| tracking error | 1.5%/yr | PASS | PASS <= 8%, FAIL > 12% |
| daily gap | -0.5 bp/day (t -0.4) | PASS | PASS >= -3 bp, FAIL < -3 bp with t <= -2 |
| costs | 0.92x (18 vs 19 bp, 113 fills) | PASS | PASS <= 1.5x, FAIL > 2x, needs 20 fills |
| drawdown | 6.7% vs 5.8% backtest | PASS | PASS <= 8.7%, FAIL > 11.6% |
| regime break | none | PASS | PASS none, FAIL any, last 20 sessions |

Paper book: Sharpe 2.33 (standard error 2.75), CAGR 42.7%, MaxDD -6.7%, turnover 0.0x, hit rate n/a.
