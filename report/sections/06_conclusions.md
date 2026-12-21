## 6. Conclusions

### Answer to the trading problem
We asked whether a systematic strategy could offer a better trade-off between return and risk than buying and holding QQQ. **Out of sample, it largely could.** Five of our six strategies earned returns close to buy-and-hold's over 2022–2026 (10–14% against 12.8% a year) with clearly less risk: annual volatility 13–19% against 23%, and maximum drawdowns of 14–27% against 35%. The most consistent improvement was **protection in bear markets**. In 2022 the trend-following and ensemble strategies roughly halved buy-and-hold's 33% loss, and mean reversion made a profit. What the strategies did *not* deliver is a reliable gain in risk-adjusted return. Their Sharpe ratio advantages over buy-and-hold are within statistical noise (Section 5.5).

### Strengths, weaknesses and limitations of each strategy
| Strategy | Main strength | Main weakness | Key limitation | Out of sample (test) |
|---|---|---|---|---|
| **1 Moving-average crossover** (§4.1) | Simple and transparent. Halved drawdowns in 2008 and 2022 while keeping most of the return | Lags at turning points; misses part of fast rebounds | Edge comes from a few deep bear markets | 3rd of 6. **Highest return** (13.6%); Sharpe 0.60 vs 0.47 |
| **2 Neural network** (§4.2) | Trained directly for risk-adjusted return, it learned trend plus volatility targeting by itself | Direction prediction from past prices failed (coin flip); results vary by random seed | The final rescaling step was added after looking at validation | 4th. Sharpe 0.52, drawdown −26.5% vs −34.8% |
| **3 Mean reversion** (§4.3) | Among the smallest drawdowns; profitable in choppy sell-offs (+25% in 2022) | Invested only ~15–20% of the time, so it misses most bull markets | Very cost-sensitive; edge disappears at 20 bps | **1st.** Sharpe 0.66, the only CI excluding zero |
| **4 Momentum + vol targeting** (§4.4) | Lowest volatility on train and test; among the smallest drawdowns | The six-month signal is slow; most of the value comes from volatility sizing, not momentum | Overlaps with strategy 1's volatility cap | 5th. Sharpe 0.51, drawdown −14.2% |
| **5 ML classifier** (§4.5) | Interpretable; best validation result; cheap to trade | Almost always invested; weak predictive power (AUC ≈ 0.53) | Validation edge rested on one well-timed exit | **6th, below buy-and-hold** (Sharpe 0.43, −35.8%) |
| **6 Ensemble** (§4.6) | Most consistent: top three in every period, never tuned | Its return can't exceed its best member's; lags in strong bull markets | Members are fairly correlated (~0.67), so diversification is limited | 2nd. Sharpe 0.61, drawdown −17.0% |

### Lessons
1. **Risk reduction is the robust benefit.** Strategies that hold less QQQ when volatility rises or trends turn down cut drawdowns in every period we tested. Higher return or higher Sharpe ratio was not robust.
2. **Volatility matters more than direction.** Our most effective ingredient was scaling exposure to recent volatility, an idea supported by the research literature. The neural network discovered it independently. Predicting whether tomorrow's price rises or falls was barely better than chance for every model we tried.
3. **Past rankings are a poor guide.** The best strategy on validation came last on test, and the worst came first. A three-year window dominated by one market regime cannot reliably identify the best strategy.
4. **Combining beats choosing.** Because we could not reliably tell which strategy was best, an equal-weight ensemble that holds all of them was the most dependable choice. It was never worse than third of six, and it beat buy-and-hold in every period.
5. **Process matters.** Keeping a test period that no decision depended on was essential. Without it, the ML classifier's validation result would have been our headline, and it did not hold up. Our validation period was less clean, because several designs were adjusted after looking at it (§4.1–4.3).

### General limitations
- **One asset, one test period.** All results are for QQQ, and the test period contains a single bear market (2022). Mean reversion's first place depends heavily on that one year.
- **Short samples and statistical noise.** With 3–5 years per evaluation period, Sharpe ratio differences of 0.1–0.2 are not statistically significant. Our conclusions rest on drawdowns and volatility rather than on rankings.
- **Simplified execution.** We assume trades fill at the closing price with a flat 5 bps cost. We ignore taxes (frequent trading would be taxed more heavily than buy-and-hold), borrowing and market impact.
- **Repeated use of the development data.** The team ran many experiments on train and validation data. Even with written rules, some selection bias is unavoidable, which is one reason the test results are weaker than the validation results.

### Further work
- Test the strategies on other indices (S&P 500, international markets) and over longer histories that include more bear markets.
- Try other ensemble designs, such as inverse-volatility weights or dropping near-duplicate members, chosen on fresh data rather than our validation period.
- Use walk-forward retraining, refitting each model every year on all data available up to that point, instead of a single fit on 2005–2018.
- Add a trend filter to mean reversion, to limit its losses in persistent declines like late 2008, and test it on fresh data.
