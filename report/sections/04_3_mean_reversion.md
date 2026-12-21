## 4.3 Strategy 3: Short-term mean reversion (RSI)

### Idea
Broad equity indices tend to over-react in the short run: after a few days of sharp selling, prices partly bounce back. Short-term reversal is one of the oldest documented return patterns (Jegadeesh, 1990), and practitioners commonly trade it on index ETFs using a very short Relative Strength Index (Wilder, 1978; Connors and Alvarez, 2008). Mean reversion is the opposite bet to the trend strategies in §4.1 and §4.4: it **buys weakness** instead of strength, holds for only a few days, and is in the market a small fraction of the time.

### Method
At the close of each day *t*, using dividend-adjusted prices only:

- Compute Wilder's RSI over *n* days, a 0–100 score of recent gains against recent losses.
- **Enter** long when RSI < *entry* (oversold). **Exit** when RSI > *exit* (recovered). Between the two, keep the current position. Positions are long (1) or flat (0) only, and capital not in QQQ earns T-bills.
- Optional settings tested:
  - a **trend filter**: only enter when price is above its 200-day average
  - a **time stop** (`max_hold`): exit after a fixed number of days even if RSI has not recovered

**Parameter selection** (`notebooks/03_mean_reversion/tuning_mean_reversion.ipynb`), following the same steps as the moving-average strategy (§4.1):
1. **Grid on train:** RSI window × entry × exit, with and without the trend filter. We picked the centre of the most stable region, the best average Sharpe over each complete 3×3 entry × exit neighbourhood within an RSI window, not the single best cell.
2. **Time stop on train.** It never improved results and was dropped; we report it as a negative result.
3. **Robustness on train and validation:** cost sensitivity, trade statistics and year-by-year returns. The volatility cap used in other slots was not applied, because a strategy that is invested only 10–20% of the time has little exposure to scale down.

One deviation from the protocol is recorded in the notebook. The first version of step 1 averaged over incomplete neighbourhoods at the edges of the grid, which pushed the pick into a corner (RSI(2), 5/50). The rule was corrected and re-run. Validation was looked at after both runs, so **the validation figures below are not a clean holdout**.

**Final configuration:** RSI(3), enter below 15, exit above 60, no trend filter, no time stop.

### Results
**Table 4.3.1: Mean-reversion strategy vs buy-and-hold** (5 bps costs; Sharpe in excess of T-bills)

| | Period | Mean daily | Std daily | Ann. mean | Ann. vol | CAGR | Cum. return | Max DD | Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| RSI(2) 10/70 + SMA200 (initial) | Train | 0.020% | 0.55% | 5.0% | 8.8% | 4.7% | 91% | −13.4% | 0.43 |
| **RSI(3) 15/60 (final)** | Train | 0.032% | 0.76% | 8.1% | 12.0% | 7.7% | 181% | −21.3% | **0.58** |
| Buy & hold | Train | 0.050% | 1.27% | 12.6% | 20.2% | **11.1%** | **338%** | −53.4% | 0.56 |
| RSI(2) 10/70 + SMA200 (initial) | Validation | 0.031% | 0.61% | 7.9% | 9.7% | 7.7% | 25% | −7.2% | 0.73 |
| **RSI(3) 15/60 (final)** | Validation | 0.027% | 0.59% | 6.8% | 9.4% | 6.6% | 21% | **−7.2%** | 0.64 |
| Buy & hold | Validation | 0.140% | 1.57% | 35.3% | 24.9% | **37.9%** | **163%** | −28.6% | **1.38** |

**Mean reversion delivers a very different return profile from the other strategies.** It is invested on only 17.5% of training days and 9.9% of validation days, so its volatility is low (12.0% on train, 9.4% on validation) and its drawdowns are small. On train its Sharpe ratio matches buy-and-hold (0.58 vs 0.56) with less than half the drawdown. It made money in 15 of the 17 development years; the only losing years were 2008 (−2.2%, against −41.7% for buy-and-hold) and 2018 (−0.1%). On validation, however, it badly trails buy-and-hold (Sharpe 0.64 vs 1.38, and 6.6% a year against 37.9%). In a strong bull market, a strategy that sits in T-bills 90% of the time cannot keep up.

**Trades.** On train the strategy made 115 round trips, held for about 5 days each. 79% of them were profitable, with an average gain of +0.9% per trade and a worst trade of −7.1%. This is the classic mean-reversion profile: many small wins and occasional larger losses.

**Table 4.3.2: Behaviour in market stress** (cumulative return; average position in brackets)

| Episode | Mean reversion | Buy & hold |
|---|---|---|
| Financial crisis (Oct 2007 – Mar 2009) | −8.8% (0.30) | −52.3% |
| Aug–Oct 2011 sell-off | **+1.3%** (0.31) | −13.1% |
| Q4 2018 sell-off | −6.3% (0.39) | −22.5% |
| COVID crash (20 Feb – 23 Mar 2020) | −1.5% (0.30) | −27.9% |
| COVID crash and rebound (20 Feb – 31 Dec 2020) | +4.0% (0.09) | +33.1% |

Because it only buys after sharp drops and sells into the bounce, the strategy lost little in every sell-off and even made money in 2011. Its weakness shows in recoveries: it was out of the market for most of the 2020 rebound.

**Robustness.** This is the most cost-sensitive of our strategies, because it trades often (about 16 times its capital per year). Train Sharpe falls from 0.64 at zero cost to 0.58 at 5 bps, 0.51 at 10 bps and 0.37 at 20 bps. The result is also sensitive to the RSI window: RSI(2) with nearby thresholds scores 0.46–0.66 on train, but RSI(5) drops to 0.24.

### Strengths, weaknesses and limitations
**Strengths.**
- It has the smallest drawdown and the lowest volatility of our five strategies on validation, and the second-smallest of each on train (after momentum, §4.4). It is positive in almost every year.
- It behaves differently from the trend strategies: it buys sell-offs that the trend strategies avoid. This makes it a natural diversifier.
- The rules are simple, and a high win rate makes it easy to follow in practice.

**Weaknesses.**
- Being invested only 10–20% of the time, it gives up most of QQQ's long-run return (7.7% vs 11.1% a year on train).
- It is highly sensitive to trading costs.
- Without a trend filter it keeps buying dips in a falling market, which is where its worst drawdown (−21% in October 2008) came from.

**Limitations.**
1. **The Sharpe differences are not statistically significant.** The 95% block-bootstrap interval for train Sharpe is [0.20, 1.01], against [0.12, 1.09] for buy-and-hold. The robust finding is the much smaller drawdown, not a higher risk-adjusted return.
2. **The validation period is not a clean holdout.** It was viewed after both versions of the grid rule, so the rise in validation Sharpe from 0.38 (first pick) to 0.64 (final) should not be read as out-of-sample evidence. The train comparison is 0.54 to 0.58.
3. **The result is narrow in one direction.** Performance holds up when the entry and exit levels change, but not when the RSI window changes.
4. **Costs.** At realistic costs above 10 bps one way, most of the edge disappears.

![Figure 4.3.1: Training-period Sharpe ratio across the parameter grid](../../notebooks/03_mean_reversion/figures/mr_heatmap_train_sharpe.png)

![Figure 4.3.2: Growth of $1, with crash close-ups](../../notebooks/03_mean_reversion/figures/mr_equity_and_crashes.png)

### References
- Connors, L. and Alvarez, C. (2008). *Short Term Trading Strategies That Work*. TradingMarkets Publishing.
- Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. *Journal of Finance*, 45(3), 881–898.
- Wilder, J. W. (1978). *New Concepts in Technical Trading Systems*. Trend Research.
