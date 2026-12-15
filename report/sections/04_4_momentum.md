## 4.4 Strategy 4: Time-series momentum with volatility targeting

### Idea
Time-series momentum asks a simple question: has this asset gone up over the recent past? If so, hold it; if not, step aside. Across dozens of futures markets, an asset's own past 12-month return predicts its next month's return (Moskowitz, Ooi and Pedersen, 2012). The usual explanation is that investors under-react to news at first and over-react later, so trends persist for months before reversing. Unlike the moving-average crossover (§4.1), which compares two smoothed price levels, momentum looks directly at the cumulative return over a fixed window.

We pair the momentum signal with **volatility targeting**: exposure is scaled down when recent volatility is high. Volatility clusters, and large losses tend to happen in high-volatility regimes, so reducing exposure when volatility spikes improves risk-adjusted returns for equity indices (Moreira and Muir, 2017; Harvey et al., 2018).

### Method
At the close of each day *t*, using dividend-adjusted prices only:

- **Signal.** Compute the return over the last *L* trading days, optionally skipping the most recent *s* days: mom*ₜ* = P*ₜ₋ₛ* / P*ₜ₋L* − 1. The signal is long (1) if mom*ₜ* > 0 and flat (0) otherwise.
- **Sizing.** Multiply the signal by min(1, σ* / σ̂*ₜ*), where σ̂*ₜ* is the annualized volatility of the last 20 daily returns and σ* is the target volatility. The position is therefore never levered and never flips sign.
- **Variants.** The same class can run *momentum only* (no sizing), *volatility targeting only* (always long, scaled), or the *combined* strategy. The two single-ingredient variants are used as controls to see what each part contributes.

As in all slots, the position chosen at the close of *t* earns the return from *t* to *t*+1, uninvested capital earns the 13-week T-bill rate, and results are net of 5 bps one-way costs.

**Parameter selection.** The rules below were fixed before any results were viewed (`notebooks/04_momentum_vol_target/tuning.ipynb`):
1. **Lookback grid on train** (momentum only): *L* ∈ {63, 126, 252} days × *s* ∈ {0, 21}. The six-month lookback with no skip was the clear peak (train Sharpe 0.68). Three months was much worse (0.39), twelve months trailed (0.53), and the classic "skip the last month" refinement hurt at every lookback (0.57 vs 0.68 at six months).
2. **Sizing grid on train** at *L* = 126: the best combined setting was a 15% volatility target.
3. **Validation, evaluated once:** the train pick, the runner-up (20% target) and the two controls. The pick was adopted because its validation drawdown was smaller than buy-and-hold's.

**Final configuration:** 126-day lookback, no skip, 15% volatility target, 20-day volatility window, long/flat.

### Results
**Table 4.4: Slot 4 vs buy-and-hold** (5 bps costs; Sharpe in excess of T-bills)

| | Period | Mean daily | Std daily | Ann. mean | Ann. vol | CAGR | Cum. return | Max DD | Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| Momentum only | Train | 0.042% | 0.87% | 10.6% | 13.9% | 10.1% | 286% | −23.3% | 0.68 |
| Vol targeting only | Train | 0.044% | 0.89% | 11.1% | 14.1% | 10.6% | 310% | −30.4% | 0.70 |
| **Combined (final)** | Train | 0.038% | 0.75% | 9.6% | **11.9%** | 9.3% | 247% | **−18.3%** | **0.71** |
| Buy & hold | Train | 0.050% | 1.27% | 12.6% | 20.2% | 11.1% | 338% | −53.4% | 0.56 |
| Momentum only | Validation | 0.082% | 1.33% | 20.7% | 21.1% | 20.3% | 74% | −32.7% | 0.94 |
| Vol targeting only | Validation | 0.091% | 0.94% | 22.8% | 14.9% | 24.3% | 92% | −13.7% | **1.48** |
| **Combined (final)** | Validation | 0.065% | 0.90% | 16.5% | **14.3%** | 16.7% | 59% | −14.7% | 1.09 |
| Buy & hold | Validation | 0.140% | 1.57% | 35.3% | 24.9% | **37.9%** | **163%** | −28.6% | 1.38 |

**On train, the combined strategy has the best risk profile of any variant.** Its volatility is 11.9% against 20.2% for buy-and-hold, and its worst drawdown is −18.3% against −53.4%, with a higher Sharpe ratio (0.71 vs 0.56). The cost is a lower return (9.3% vs 11.1% a year). **On validation it trails buy-and-hold on Sharpe (1.09 vs 1.38)**, although it still halves the drawdown. The momentum signal was out of the market during parts of the 2019–2021 rally and never got the time back. The controls show where the value comes from: volatility targeting alone was the strongest variant on validation (Sharpe 1.48), while the momentum signal alone had a *larger* validation drawdown than buy-and-hold (−32.7%).

**Table 4.5: Behaviour in market stress** (cumulative return; average position in brackets)

| Episode | Combined | Buy & hold |
|---|---|---|
| Financial crisis (Oct 2007 – Mar 2009) | **−13.1%** (0.15) | −52.3% |
| Aug–Oct 2011 sell-off | −7.7% (0.18) | −13.1% |
| Q4 2018 sell-off | −8.8% (0.33) | −22.5% |
| COVID crash (20 Feb – 23 Mar 2020) | −13.2% (0.33) | −27.9% |
| COVID crash and rebound (20 Feb – 31 Dec 2020) | +9.3% (0.56) | +33.1% |

In slow bear markets the strategy works as intended: during the 2008 crisis it averaged only 15% invested and lost 13% against 52% for buy-and-hold. In the fast COVID crash the volatility scaling cut the loss roughly in half. The six-month signal then stayed negative while the market rebounded, so the strategy captured little of the 2020 recovery.

**Robustness.** Costs matter little: train Sharpe falls from 0.74 to 0.62, and validation from 1.11 to 1.03, as one-way costs rise from 0 to 20 bps. The strategy turns over about 7 times its capital a year, mostly through small daily adjustments to the volatility scaling.

### Strengths, weaknesses and limitations
**Strengths.**
- It has the lowest volatility and the smallest training-period drawdown of our five strategies.
- It avoided most of the 2008 crisis.
- It is simple, with only two meaningful parameters, and it is cheap to trade.

**Weaknesses.**
- A six-month lookback reacts slowly to reversals. It missed most of the 2020 rebound and lost in 2011 (−11.2% for the calendar year, against +3.5% for buy-and-hold).
- It earns less than buy-and-hold in strong bull markets, which is when QQQ makes most of its money.
- Its drawdown protection comes mostly from the volatility scaling, not the momentum signal.

**Limitations.**
1. **The Sharpe differences are not statistically significant.** The 95% block-bootstrap interval for the combined strategy's validation Sharpe is [0.01, 2.25], against [0.29, 2.68] for buy-and-hold. The robust finding is the lower volatility and drawdown.
2. **The signal adds little beyond volatility targeting.** Volatility targeting alone matched the combined strategy's train Sharpe (0.70 vs 0.71) and beat it on validation (1.48 vs 1.09). The momentum signal's main contribution is cutting the train drawdown from −30.4% to −18.3%.
3. **Overlap with Slot 1.** The final moving-average strategy (§4.1) also uses a volatility cap. The two strategies differ in their trend signal (moving-average crossover with fast re-entry, against a six-month return), and the comparison in Section 5 should be read in that light.
4. **The validation period has little power to tell settings apart.** In a three-year bull market, any strategy that steps out of the market looks worse. The choice rests mainly on the 14-year training period, which includes real bear markets.

*Figures:* 4.9 Train Sharpe by lookback and skip: `notebooks/04_momentum_vol_target/figures/heatmap_train_sharpe.png` · 4.10 Growth of $1 with crash close-ups: `notebooks/04_momentum_vol_target/figures/equity_and_crashes.png` · 4.11 Drawdowns: `notebooks/04_momentum_vol_target/figures/drawdowns.png` · Results: `results/strategies/momentum_vol_target/`

![Figure 4.10](../../notebooks/04_momentum_vol_target/figures/equity_and_crashes.png)

### References
- Harvey, C. R., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M. and Van Hemert, O. (2018). The impact of volatility targeting. *Journal of Portfolio Management*, 45(1), 14–33.
- Moreira, A. and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611–1644.
- Moskowitz, T. J., Ooi, Y. H. and Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*, 104(2), 228–250.
