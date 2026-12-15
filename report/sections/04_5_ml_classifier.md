## 4.5 Strategy 5: Machine-learning classifier

### Idea
Rather than hand-crafting a single trading rule, we let a statistical model learn which combination of standard technical indicators predicts QQQ's next move. Machine-learning methods have found modest but real predictability in equity returns, mostly by combining many weak signals (Gu, Kelly and Xiu, 2020; Krauss, Do and Huck, 2017). The model gives a probability that QQQ will rise; we hold QQQ when that probability is above a cut-off and hold T-bills otherwise. Compared with the neural network (§4.2), this slot uses simpler, more interpretable models on a richer, hand-built feature set.

### Method
- **Features (17, all computed from data up to the close of day *t*):**
  - price relative to its 10-, 20-, 50-, 100- and 200-day averages
  - the 50/200-day average ratio
  - RSI(14) and MACD (line, signal, histogram)
  - Bollinger %B
  - 20- and 60-day volatility
  - 1-, 3- and 12-month momentum
  - distance from the 1-year high
- **Target:** whether QQQ's return over the next *h* trading days is positive. Labels exist only for training rows whose future price is known, so the last *h* training rows are dropped rather than mislabelled.
- **Models:**
  - logistic regression, with features standardized using training-set statistics
  - gradient-boosted trees (scikit-learn defaults)
- **Trading rule:** long (1) if the predicted probability is above the threshold, otherwise flat (0). The position is re-evaluated daily, even for a 5-day target.

**Parameter selection.** The rules below were fixed before the search (`notebooks/05_ml_classifier/tuning.ipynb`):
1. **12 settings:** model (logistic, boosting) × horizon (1, 5 days) × threshold (0.50, 0.55, 0.60).
2. **Walk-forward ranking inside train.** Each setting was refit on 2005–2009, 2005–2012 and 2005–2015 and traded on the following three years. This gives genuinely out-of-sample 2010–2018 returns, on which settings were ranked by Sharpe. The top two per model went forward.
3. **Validation, evaluated once,** with the plan's four sanity checks:
   - drawdown no worse than buy-and-hold
   - no sign of overfitting
   - robust to 10 bps costs
   - at least 10 trades

   Ties within 0.1 Sharpe favoured the higher Calmar ratio, then the simpler model.

| Candidate | Walk-forward Sharpe 2010–18 | Validation Sharpe | Validation max DD | Checks failed |
|---|---|---|---|---|
| **Logistic, 5-day, 0.50** | **0.75** | **1.78** | **−13.2%** | 0 |
| Logistic, 1-day, 0.50 | 0.73 | 1.38 | −18.3% | 1 |
| Boosting, 5-day, 0.50 | 0.62 | 1.11 | −26.5% | 1 |
| Boosting, 5-day, 0.55 | 0.47 | 0.83 | −24.3% | 2 |

**Final configuration:** logistic regression, 5-day target, 0.50 threshold.

### Results
**Table 4.6: Slot 5 vs buy-and-hold** (5 bps costs; Sharpe in excess of T-bills)

| | Period | Mean daily | Std daily | Ann. mean | Ann. vol | CAGR | Cum. return | Max DD | Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| **Logistic, 5-day (final)** | Train* | 0.054% | 1.21% | 13.7% | 19.2% | 12.6% | 426% | −43.1% | 0.65 |
| Buy & hold | Train | 0.050% | 1.27% | 12.6% | 20.2% | 11.1% | 338% | −53.4% | 0.56 |
| **Logistic, 5-day (final)** | Validation | 0.129% | 1.12% | 32.6% | **17.8%** | 36.3% | 153% | **−13.2%** | **1.78** |
| Buy & hold | Validation | 0.140% | 1.57% | 35.3% | 24.9% | **37.9%** | **163%** | −28.6% | 1.38 |

\*Train figures use the model fitted on the whole training period, so they are in-sample. The fair training-period comparison is the walk-forward Sharpe of 0.75 on 2010–2018.

**On validation, this is the strongest of our five strategies.** It earned nearly the same return as buy-and-hold (36.3% vs 37.9% a year) with less than three-quarters of the volatility and less than half the drawdown, for a Sharpe ratio of 1.78 against 1.38. On train its advantage is smaller: Sharpe 0.65 against 0.56, and a still-large drawdown of −43% in 2008.

**What the model actually does.** The classifier is long on 98% of training days and 89% of validation days, so in practice it is **buy-and-hold that steps aside occasionally**. Its predictive power is weak: the area under the ROC curve is 0.54 on train and 0.53 on validation, where 0.50 is a coin flip. The coefficients are easy to interpret:
- The strongest positive feature is price relative to its 50-day average, a trend signal.
- The strongest negative ones are the MACD and the short-term price-to-average gaps (10- and 20-day), a short-term reversal signal.

So the model learned "stay invested while the medium-term trend is up, but step aside after sharp short-term run-ups or when volatility spikes".

**Table 4.7: Behaviour in market stress** (cumulative return; average position in brackets)

| Episode | Classifier | Buy & hold |
|---|---|---|
| Financial crisis (Oct 2007 – Mar 2009) | −39.1% (0.89) | −52.3% |
| Q4 2018 sell-off | −24.3% (0.93) | −22.5% |
| COVID crash (20 Feb – 23 Mar 2020) | **−5.0%** (0.35) | −27.9% |
| COVID crash and rebound (20 Feb – 31 Dec 2020) | **+35.7%** (0.67) | +33.1% |

Table 4.7 explains the validation result. **Most of the classifier's validation advantage comes from one episode.** It cut exposure to about a third during the COVID crash, losing 5% against 28%, and re-entered in time for the rebound. In slower sell-offs it stayed mostly invested: in 2008 it was 89% invested and lost 39%, and in Q4 2018 it did slightly worse than buy-and-hold.

**Robustness.** Costs barely matter, because the strategy trades rarely (53 position changes over 14 years of training). Validation Sharpe moves from 1.81 to 1.72 as one-way costs rise from 0 to 20 bps.

### Strengths, weaknesses and limitations
**Strengths.**
- It has the highest validation Sharpe ratio and the smallest validation drawdown of our five strategies, while keeping almost all of buy-and-hold's return.
- It trades rarely and cheaply.
- The model is interpretable, and its behaviour matches known effects: medium-term trend and short-term reversal.
- Selection used walk-forward testing inside the training period and a single look at validation.

**Weaknesses.**
- It is nearly always invested, so it offers little protection in slow, grinding bear markets (2008: −39%).
- Its predictive accuracy is barely better than chance (AUC about 0.53).
- Gradient boosting, the more flexible model, overfit badly. Its in-sample train Sharpe was 1.91, but its walk-forward Sharpe was only 0.62.

**Limitations.**
1. **The validation edge rests largely on one event.** A large part of the outperformance comes from the five weeks of the COVID crash. A single well-timed exit in a three-year window is weak evidence.
2. **The Sharpe difference is not conclusive.** The 95% block-bootstrap interval for validation Sharpe is [0.79, 2.92], against [0.29, 2.68] for buy-and-hold. The intervals overlap substantially.
3. **Weak prediction is consistent with the research.** Our literature screen (Appendix) found next-day direction prediction from price data to be close to a coin flip, and the 5-day horizon is only marginally better. The test period (2022 onward) is the real check.
4. **Small search.** Only 12 settings were tried, with default model capacity. That limits overfitting, but it leaves feature selection and regularization unexplored.

*Figures:* 4.12 Walk-forward search: `notebooks/05_ml_classifier/training_search.png` · 4.13 Growth of $1: `results/strategies/ml_classifier/tuned/equity.png` · 4.14 Drawdowns: `results/strategies/ml_classifier/tuned/drawdown.png` · Full search log: `notebooks/05_ml_classifier/tuning_results.json`

![Figure 4.13](../../results/strategies/ml_classifier/tuned/equity.png)

### References
- Gu, S., Kelly, B. and Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Krauss, C., Do, X. A. and Huck, N. (2017). Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500. *European Journal of Operational Research*, 259(2), 689–702.
