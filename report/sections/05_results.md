## 5. Results: comparing the strategies

This section compares all six strategies and buy-and-hold on the same footing. The figures are net of 5 bps costs, cash earns T-bills, and Sharpe and Sortino ratios are measured in excess of T-bills. The **test period (2022–2026) is the out-of-sample result**: it was evaluated once, after every strategy was frozen (Section 3). Train and validation figures are shown for comparison, but every strategy's parameters were chosen on them, so they flatter the strategies. Full tables with Sortino, Calmar and exposure are in `results/final/`.

### 5.1 Out-of-sample results (test period, 3 Jan 2022 – 30 Oct 2026)

**Table 5.1: Expected return, standard deviation and risk, test period** (1,212 trading days)

| Strategy | Mean daily return | Std of daily returns | Ann. mean return | Ann. std (volatility) | CAGR | Cumulative return | Max drawdown | Sharpe |
|---|---|---|---|---|---|---|---|---|
| Buy & hold (benchmark) | 0.059% | 1.46% | 14.7% | 23.2% | 12.8% | 79% | −34.8% | 0.47 |
| 1 Moving-average crossover | 0.056% | 1.08% | 14.2% | 17.2% | **13.6%** | **85%** | −19.2% | 0.60 |
| 2 Neural network | 0.055% | 1.19% | 13.7% | 18.8% | 12.7% | 78% | −26.5% | 0.52 |
| 3 Mean reversion | 0.050% | 0.84% | 12.6% | 13.3% | 12.4% | 76% | **−14.2%** | **0.66** |
| 4 Momentum + vol targeting | 0.042% | 0.82% | 10.5% | **13.0%** | 10.1% | 59% | **−14.2%** | 0.51 |
| 5 ML classifier | 0.054% | 1.43% | 13.7% | 22.7% | 11.7% | 71% | −35.8% | 0.43 |
| 6 Ensemble (equal weight) | 0.051% | 0.94% | 13.0% | 15.0% | 12.6% | 77% | −17.0% | 0.61 |

**Five of the six strategies beat buy-and-hold out of sample on a risk-adjusted basis.** They earned annual returns similar to the benchmark's (10–14% against 12.8%) with considerably less risk: annual volatility of 13–19% against 23%, and maximum drawdowns of 14–27% against 35%. The moving-average crossover even earned a slightly *higher* return than buy-and-hold (13.6% vs 12.8% a year) with three-quarters of its volatility.

The exception is the **ML classifier**. It stayed almost fully invested (96% on average) and did no better than buy-and-hold on any measure.

Figure 5.1 (`results/figures/risk_return_test.png`) plots each strategy's annual return against its volatility. Four strategies (moving average, neural network, ensemble and mean reversion) sit **to the left of buy-and-hold at about the same height**: similar return for less risk, with the moving average slightly higher. Momentum has the least risk but also clearly less return, and the classifier sits close to buy-and-hold.

### 5.2 The 2022 bear market
The test period opened with QQQ's worst year in our sample after 2008, a 33% loss driven by rising interest rates. That year separates the strategies most clearly.

**Table 5.2: Calendar-year returns in the test period**

| Strategy | 2022 | 2023 | 2024 | 2025 | 2026 (to Oct) |
|---|---|---|---|---|---|
| Buy & hold | −32.6% | **+54.9%** | **+25.6%** | **+20.8%** | +12.8% |
| 1 Moving-average crossover | −17.7% | +43.1% | +24.7% | +13.1% | +11.2% |
| 2 Neural network | −24.4% | +49.2% | +23.7% | +12.4% | +13.4% |
| 3 Mean reversion | **+25.0%** | +9.0% | +14.0% | +4.4% | +8.4% |
| 4 Momentum + vol targeting | −12.7% | +29.5% | +21.7% | +9.5% | +5.5% |
| 5 ML classifier | −33.5% | **+54.9%** | +22.4% | +17.1% | **+15.6%** |
| 6 Ensemble | −13.9% | +36.4% | +21.5% | +11.6% | +11.0% |

Three distinct behaviours appear:
- **Trend and volatility-based strategies** (moving average, momentum, ensemble) cut the 2022 loss by roughly 45–60% (−13% to −18% against −33%), by stepping aside as the downtrend developed and volatility rose. They then lagged the strong 2023 rebound, because they re-entered gradually. This is the expected trade-off.
- **Mean reversion made +25% in 2022.** 2022 was a volatile, choppy decline with frequent sharp sell-offs followed by bounces, which is exactly the pattern a buy-the-dip strategy exploits. The cost appears in the bull years after, when it was invested only about a fifth of the time and earned 4–14% while QQQ earned 21–55%.
- **The ML classifier behaved like buy-and-hold**, falling 33.5% in 2022 and rising 54.9% in 2023. Its predicted probabilities rarely fell below the 50% cut-off, so it almost never stepped aside.

### 5.3 All periods at a glance
**Table 5.3: Annual mean return, annual standard deviation and Sharpe ratio by period**

| Strategy | Train (2005–18): ann. mean / ann. std / Sharpe | Validation (2019–21): ann. mean / ann. std / Sharpe | Test (2022–26): ann. mean / ann. std / Sharpe |
|---|---|---|---|
| Buy & hold | 12.6% / 20.2% / 0.56 | 35.3% / 24.9% / 1.38 | 14.7% / 23.2% / 0.47 |
| 1 Moving-average crossover | 12.5% / 14.8% / 0.76 | 26.4% / 17.8% / 1.44 | 14.2% / 17.2% / 0.60 |
| 2 Neural network | 12.7% / 15.9% / 0.72 | 23.5% / 14.8% / 1.53 | 13.7% / 18.8% / 0.52 |
| 3 Mean reversion | 8.1% / 12.0% / 0.58 | 6.8% / 9.4% / 0.64 | 12.6% / 13.3% / 0.66 |
| 4 Momentum + vol targeting | 9.6% / 11.9% / 0.71 | 16.5% / 14.3% / 1.09 | 10.5% / 13.0% / 0.51 |
| 5 ML classifier | 13.7% / 19.2% / 0.65 | 32.6% / 17.8% / 1.78 | 13.7% / 22.7% / 0.43 |
| 6 Ensemble | 11.4% / 12.9% / 0.79 | 21.2% / 13.4% / 1.52 | 13.0% / 15.0% / 0.61 |

In every period, every strategy had a lower standard deviation than buy-and-hold. Four of the six (the moving average, neural network, ML classifier and ensemble) kept a broadly similar mean return in train and test. Mean reversion and momentum gave up more return for their lower risk, except in the test period. **Reducing risk while largely keeping the return is the consistent result.**

### 5.4 Did the development periods predict the test?
**Table 5.4: Sharpe-ratio rank among the six strategies** (in brackets: did it beat buy-and-hold's Sharpe?)

| Strategy | Train | Validation | Test |
|---|---|---|---|
| 1 Moving-average crossover | 2 (yes) | 4 (yes) | 3 (yes) |
| 2 Neural network | 3 (yes) | 2 (yes) | 4 (yes) |
| 3 Mean reversion | 6 (yes) | 6 (no) | **1** (yes) |
| 4 Momentum + vol targeting | 4 (yes) | 5 (no) | 5 (yes) |
| 5 ML classifier | 5 (yes) | **1** (yes) | **6 (no)** |
| 6 Ensemble | **1** (yes) | 3 (yes) | 2 (yes) |

**The rankings did not persist.**
- **The ML classifier ranked first on validation and last on test.** Our pre-agreed selection rule (pick the highest validation Sharpe, subject to drawdown, overfitting, cost and activity checks) chose it, and on this evidence it was the wrong pick. §4.5 had warned why: its validation lead rested largely on one well-timed exit during the COVID crash, and its predictive accuracy was close to chance (AUC ≈ 0.53).
- **Mean reversion ranked last on validation and first on test.** Its edge depends on market regime. It does nothing in a smooth bull market (validation) and thrives in a volatile, choppy one (2022).
- **The ensemble was the only strategy in the top three in every period** (1st, 3rd and 2nd). It also beat buy-and-hold every time, as did the moving-average crossover and the neural network.

Two lessons follow. First, a three-year validation window dominated by one market regime is a poor guide to which strategy will do best next. Second, **combining strategies was more reliable than trying to pick the best one**, which is the main practical argument for the ensemble.

### 5.5 How confident can we be?
**Table 5.5: Test-period Sharpe ratio with 95% confidence interval** (moving-block bootstrap, 20-day blocks)

| Strategy | Sharpe | 95% CI | Sharpe at 0 / 10 / 20 bps costs |
|---|---|---|---|
| Buy & hold | 0.47 | [−0.18, 1.44] | 0.47 / 0.47 / 0.47 |
| 1 Moving-average crossover | 0.60 | [−0.04, 1.61] | 0.61 / 0.59 / 0.57 |
| 2 Neural network | 0.52 | [−0.15, 1.48] | 0.53 / 0.52 / 0.51 |
| 3 Mean reversion | 0.66 | **[0.12, 1.22]** | 0.72 / 0.60 / **0.48** |
| 4 Momentum + vol targeting | 0.51 | [−0.15, 1.50] | 0.53 / 0.48 / 0.44 |
| 5 ML classifier | 0.43 | [−0.21, 1.39] | 0.44 / 0.43 / 0.41 |
| 6 Ensemble | 0.61 | [−0.01, 1.54] | 0.63 / 0.59 / 0.55 |

- **The Sharpe ratio differences are not statistically significant.** Every interval overlaps buy-and-hold's. With under five years of data, a gap of 0.1–0.2 in Sharpe ratio cannot be distinguished from luck. Mean reversion is the only strategy whose interval excludes zero, because its returns were the steadiest.
- **The reduction in risk is much more robust than the gain in Sharpe ratio.** The lower volatility and smaller drawdowns follow directly from holding less QQQ when markets are turbulent, and they appear in every period and for almost every strategy.
- **Costs** barely affect the trend strategies, which trade gradually. They matter a great deal for mean reversion, which trades about 16 times its capital a year: at 20 bps one-way its edge over buy-and-hold disappears (0.48 vs 0.47).

*Figures:* 5.1 Risk vs return, test: `results/figures/risk_return_test.png` · 5.2 Growth of $1, test: `results/figures/equity_test.png` · 5.3 Drawdowns, test: `results/figures/drawdown_test.png` · 5.4 Growth of $1, 2005–2026: `results/figures/equity_all.png`

![Figure 5.1](../../results/figures/risk_return_test.png)
![Figure 5.2](../../results/figures/equity_test.png)
