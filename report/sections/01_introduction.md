## 1. The trading problem and objectives

### The asset
Our team was assigned **QQQ, the Invesco QQQ Trust**, an exchange-traded fund that tracks the Nasdaq-100 index: the 100 largest non-financial companies listed on the Nasdaq exchange. It is one of the most heavily traded securities in the world, so it can be bought and sold in size at very low cost, which makes it a realistic vehicle for a trading strategy.

QQQ is a demanding asset to time. It is concentrated in large technology companies, so it combines high long-run growth with large, sudden losses. Over our sample (January 2005 to October 2026), buy-and-hold earned **14.9% a year** (with dividends reinvested) and grew $1 into about $21, with **21.6% annual volatility**. Along the way it lost **53%** in the 2008 financial crisis, **28%** in five weeks during the 2020 COVID crash, and **35%** in the 2022 rate-driven bear market. That mix of strong drift and occasional deep drawdowns sets up the trade-off we study. A strategy that steps out of the market can avoid the crashes, but every day out of the market risks missing part of the rise.

### The problem
Can a systematic, rules-based strategy, using only information available at the time, deliver a **better trade-off between return and risk** than simply buying and holding QQQ? We do not ask whether a strategy can earn the highest return. In a market that rose more than 11-fold from 2005 to 2021, that bar is very hard to clear by stepping out of the market. We ask whether it can earn a comparable return with lower volatility and smaller drawdowns.

### Objectives
Following the project brief, we:

1. **Design and implement** several trading strategies based on different analytical techniques, in Python. We built five individual strategies plus an ensemble that combines them:

   | | Strategy | Technique | Section |
   |---|---|---|---|
   | 1 | Moving-average crossover | Trend following with technical indicators | §4.1 |
   | 2 | Neural network | Machine learning (multi-layer perceptron) on past prices | §4.2 |
   | 3 | Mean reversion | Short-term reversal using the RSI oscillator | §4.3 |
   | 4 | Momentum with volatility targeting | Time-series momentum and risk-based position sizing | §4.4 |
   | 5 | ML classifier | Statistical learning (logistic regression) on technical indicators | §4.5 |
   | 6 | Ensemble | Equal-weight combination of strategies 1–5 | §4.6 |

2. **Backtest** each strategy on 22 years of daily data with a common engine, using realistic trading costs and no look-ahead bias (Sections 2 and 3).
3. **Estimate** for each strategy the **expected (average) return and the standard deviation of returns**, daily and annualized, together with the **cumulative return** and **maximum drawdown**.
4. **Compare** the strategies' risk-return characteristics with each other and with a **buy-and-hold benchmark**.
5. **Evaluate out of sample.** Each strategy was designed and tuned on 2005–2018, checked on 2019–2021, and then tested **once** on 2022–2026. That final period was not used for any decision (Section 5).
6. **Assess** the strengths, weaknesses and limitations of each strategy (each part of Section 4, and Section 6).

### Summary of findings
Out of sample, **five of the six strategies beat buy-and-hold on risk-adjusted return** (Sharpe ratio) while earning similar annual returns (10–14% against 12.8%). Four of them cut its maximum drawdown by 45–59%, and the neural network cut it by 24%. The ranking of strategies did **not** carry over from one period to the next. The strategy that looked best on validation (the ML classifier) came last on test, and the one that looked worst (mean reversion) came first. The **equal-weight ensemble** was the only strategy in the top three in every period. The robust benefit of these strategies is **risk reduction**. Their Sharpe ratio differences are within statistical noise.

### Structure of the report
- **Section 2:** the data
- **Section 3:** the backtesting procedure and how look-ahead bias is avoided
- **Section 4:** each strategy in turn, with its method, tuning, development-period results, strengths and weaknesses
- **Section 5:** all strategies compared, including the out-of-sample test
- **Section 6:** conclusions
- **Appendix:** how to reproduce every number in the report
