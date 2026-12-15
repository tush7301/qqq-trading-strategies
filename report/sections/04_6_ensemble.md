## 4.6 Strategy 6: Ensemble of the five strategies

### Idea
Each of the five strategies in §4.1–4.5 makes its mistakes at different times. The trend strategies are late at turning points, mean reversion sits out bull markets, and the classifier rarely steps aside in slow bear markets. Combining them should therefore give smoother returns than any single one. This is the same diversification argument as holding several assets, applied to trading signals. Ensembles are standard practice in forecasting and machine learning because averaging many imperfect models usually reduces error variance more than it gives up in accuracy (Timmermann, 2006).

### Method
- **Members:** the five final strategies, each with its own tuned settings and each fitted on the training period only.
- **Equal-weight ensemble (main version):** each day, the position is the average of the five members' positions. Because every member is long/flat, the ensemble position is between 0 and 1. For example, if three members are fully long and two are flat, the ensemble is 60% invested.
- **Majority vote (variant):** fully long when at least three of the five members are long, otherwise flat.

**The design was fixed before any ensemble result was computed**, and committed to the repository first. We deliberately did **not** estimate weights from performance. With only five members and a three-year validation window, weights fitted to past Sharpe ratios would mostly fit noise, and the literature finds that simple equal weights are hard to beat out of sample for exactly this reason (Timmermann, 2006). The equal-weight version is the ensemble we report; the vote is shown for comparison only.

Averaging positions is equivalent to holding one-fifth of the capital in each strategy. The ensemble's daily return is therefore the average of its members' returns, apart from slightly lower trading costs when members trade in opposite directions on the same day.

### Results
**Table 4.6a: Ensemble vs buy-and-hold** (5 bps costs; Sharpe in excess of T-bills)

| | Period | Mean daily | Std daily | Ann. mean | Ann. vol | CAGR | Cum. return | Max DD | Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| **Equal-weight ensemble** | Train | 0.045% | 0.81% | 11.4% | **12.9%** | 11.1% | 335% | **−26.9%** | **0.79** |
| Majority vote | Train | 0.057% | 1.15% | 14.4% | 18.2% | 13.6% | 498% | −37.0% | 0.73 |
| Buy & hold | Train | 0.050% | 1.27% | 12.6% | 20.2% | 11.1% | 338% | −53.4% | 0.56 |
| **Equal-weight ensemble** | Validation | 0.084% | 0.84% | 21.2% | **13.4%** | 22.5% | 84% | **−11.1%** | **1.52** |
| Majority vote | Validation | 0.103% | 1.35% | 25.9% | 21.4% | 26.6% | 103% | −32.7% | 1.17 |
| Buy & hold | Validation | 0.140% | 1.57% | 35.3% | 24.9% | **37.9%** | **163%** | −28.6% | 1.38 |

**Table 4.6b: Ensemble vs its members** (Sharpe ratio; rank among the six strategies in brackets)

| Strategy | Train Sharpe | Validation Sharpe | Validation max DD |
|---|---|---|---|
| **Equal-weight ensemble** | **0.79 (1st)** | 1.52 (3rd) | −11.1% |
| ML classifier (§4.5) | 0.65 (5th) | **1.78 (1st)** | −13.2% |
| Neural network (§4.2) | 0.72 (3rd) | 1.53 (2nd) | −16.2% |
| Moving-average crossover (§4.1) | 0.76 (2nd) | 1.44 (4th) | −19.0% |
| Momentum (§4.4) | 0.71 (4th) | 1.09 (5th) | −14.7% |
| Mean reversion (§4.3) | 0.58 (6th) | 0.64 (6th) | **−7.2%** |
| Buy & hold | 0.56 | 1.38 | −28.6% |

**The equal-weight ensemble is the most consistent strategy.** It has the highest Sharpe ratio on train and the third-highest on validation, a statistical tie with the neural network (1.52 vs 1.53). It is the only strategy in the top three in both periods. Each individual strategy that does best in one period does noticeably worse in the other. On train the ensemble matched buy-and-hold's compound return (11.1% a year) with about two-thirds of the volatility and half the maximum drawdown. On validation it gave up return in the bull market (22.5% vs 37.9%) but had the smallest drawdown of any strategy invested more than 15% of the time (−11.1%).

The **majority vote** did worse. Turning five votes into an all-or-nothing position throws away information. When members disagree, the vote is fully in or fully out, whereas the average holds a partial position. On validation the vote was invested 97% of the time and suffered almost the full COVID drawdown (−32.7%).

**How much does combining help?** Less than one might hope, because the members are similar. The average correlation between members' daily returns is 0.67 on train and 0.70 on validation. Four of the five are trend-following in some form: the moving average, momentum, the neural network (which learned volatility targeting plus trend) and the classifier (which mostly stays long while the trend is up). The neural network and the classifier are almost the same bet (correlation 0.95). **Mean reversion is the only real diversifier** (correlation 0.28–0.60 with the others). It contributes little return, but it was flat or positive in several sell-offs where the trend strategies lost.

**Table 4.6c: Behaviour in market stress** (cumulative return)

| Episode | Ensemble | Best member | Worst member | Buy & hold |
|---|---|---|---|---|
| Financial crisis (Oct 2007 – Mar 2009) | −24.9% | −8.8% (mean rev.) | −39.1% (ML) | −52.3% |
| Aug–Oct 2011 sell-off | −10.1% | +1.3% (mean rev.) | −18.3% (ML) | −13.1% |
| Q4 2018 sell-off | −13.7% | −6.3% (mean rev.) | −24.3% (ML) | −22.5% |
| COVID crash (20 Feb – 23 Mar 2020) | −10.8% | −1.5% (mean rev.) | −18.2% (MA) | −27.9% |
| COVID crash and rebound (2020) | +14.9% | +35.7% (ML) | +4.0% (mean rev.) | +33.1% |

As expected from averaging, the ensemble is never the best or the worst strategy in any episode, but it always beats buy-and-hold in a sell-off. Its only losing development years were 2008 (−16.0%, against −41.7% for buy-and-hold) and 2011 (−0.7%).

**Robustness.** Train Sharpe moves from 0.81 to 0.72, and validation from 1.54 to 1.47, as one-way costs rise from 0 to 20 bps. The ensemble trades often (turnover about 5.8 times capital a year) because some members adjust their size daily, but in small steps.

### Strengths, weaknesses and limitations
**Strengths.**
- It is the most consistent performer across periods, with no tuning of its own and therefore no extra risk of overfitting.
- It has lower volatility and drawdown than all but the most defensive members, while keeping most of the return of the stronger ones.
- It does not depend on any single model being right, which matters because our evidence (§4.1–4.5) cannot reliably separate the members' Sharpe ratios.

**Weaknesses.**
- By construction it can never beat its best member.
- In a strong bull market it lags buy-and-hold, because on average it is only about two-thirds invested.

**Limitations.**
1. **Limited diversification.** With an average correlation of 0.67, most of the risk is shared trend exposure. The ensemble mainly smooths *when* the trend strategies step aside, rather than combining independent bets.
2. **The Sharpe differences are not statistically significant.** The 95% block-bootstrap interval for the ensemble's validation Sharpe is [0.50, 2.65], against [0.29, 2.68] for buy-and-hold. As elsewhere, the robust gain is in volatility and drawdown.
3. **Equal weights are a choice, not an optimum.** Weighting by inverse volatility, or dropping one of the two near-duplicate members (neural network or classifier), might do better. We did not test these, to avoid choosing the ensemble on the same validation data used to choose its members.

*Figures:* 4.15 Correlation of members' daily returns: `notebooks/06_ensemble/figures/member_correlation.png` · 4.16 Ensemble vs members and buy-and-hold, with drawdowns: `notebooks/06_ensemble/figures/ensemble_vs_members.png` · Results: `results/strategies/ensemble/{mean,vote}/` · Reproduce: `python notebooks/06_ensemble/ensemble_analysis.py`

![Figure 4.16](../../notebooks/06_ensemble/figures/ensemble_vs_members.png)

### References
- Timmermann, A. (2006). Forecast combinations. In G. Elliott, C. W. J. Granger and A. Timmermann (eds.), *Handbook of Economic Forecasting*, Vol. 1, 135–196. Elsevier.
