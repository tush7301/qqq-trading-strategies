## 3. Backtesting procedure

All six strategies and the benchmark are run through **one shared backtest engine** (`src/qqq/backtest.py`) with identical data, costs and timing. The only difference between strategies is the position each one asks for.

### What a strategy produces
On each trading day *t*, a strategy outputs a **position** *pₜ* between 0 and 1 (all our final strategies are long/flat): the fraction of capital held in QQQ. *pₜ* = 1 is fully invested, *pₜ* = 0 is entirely in T-bills, and *pₜ* = 0.6 means 60% in QQQ and 40% in T-bills. Strategies that size their positions (§4.1, §4.2, §4.4, §4.6) use fractional values; the others are all-in or all-out.

### How returns are computed
The position decided with information up to the **close of day *t*** is held from that close to the close of day *t* + 1. The daily return of a strategy is

  *Rₜ* = *pₜ₋₁* · *rₜ* + (1 − *pₜ₋₁*) · *r*ᶠₜ − *c* · |*pₜ₋₁* − *pₜ₋₂*|

where *rₜ* is QQQ's total return on day *t* and *r*ᶠₜ is the daily T-bill return. The three terms are:
- the return on the share held in QQQ
- the interest earned on the share held in cash
- the cost of the trade made at the previous close

The **one-day lag is applied by the engine, never by the strategies**, so it can't be forgotten or applied twice.

- **Transaction costs:** *c* = 5 basis points (0.05%) per unit of capital traded, each way. That is conservative for QQQ, whose bid-ask spread is typically one cent on a share price of several hundred dollars (well under one basis point), and it allows for spread, slippage and commissions. Each strategy is also tested at 0, 10 and 20 bps.
- **Cash** earns the 13-week T-bill rate known at the previous close (Section 2).
- **No leverage, no shorting, no taxes.** Positions never exceed 100% of capital. We assume trades execute at the closing price.

### Performance measures
All measures are computed from the daily returns *Rₜ* over *n* days in a period (`src/qqq/metrics.py`):

| Measure | Formula | Brief requirement |
|---|---|---|
| **Expected (mean) daily return** | *μ* = (1/*n*) Σ *Rₜ* | ✔ average return |
| **Standard deviation of daily returns** | *σ* = sample std of *Rₜ* | ✔ standard deviation |
| **Annualized mean return** | 252 · *μ* | ✔ annualized |
| **Annualized standard deviation (volatility)** | √252 · *σ* | ✔ annualized |
| Compound annual growth rate (CAGR) | (Π(1 + *Rₜ*))^(252/*n*) − 1 | |
| **Cumulative return** | Π(1 + *Rₜ*) − 1 | ✔ |
| **Maximum drawdown** | the largest fall from a previous peak of the growth-of-$1 curve | ✔ |
| Sharpe ratio | √252 · mean(*Rₜ* − *r*ᶠₜ) / std(*Rₜ* − *r*ᶠₜ) | risk-adjusted comparison |
| Sortino ratio | as Sharpe, but dividing by the standard deviation of negative excess returns only | |
| Calmar ratio | CAGR / \|maximum drawdown\| | |

The **arithmetic** annualized mean (252 · *μ*) and the **geometric** CAGR are both reported. The first is the textbook "expected return"; the second is the growth rate an investor actually experiences. The gap between them grows with volatility, by roughly *σ*²/2 a year. Every strategy is compared with **buy-and-hold QQQ**, run through the same engine.

**Statistical uncertainty.** A Sharpe ratio estimated from a few years of daily data is very noisy. We report 95% confidence intervals from a **moving-block bootstrap**: 2,000 resamples of 20-day blocks, which preserves the clustering of volatility. A difference between two strategies is only treated as meaningful if it is large relative to these intervals.

### Avoiding look-ahead bias
Look-ahead bias, using information that would not have been available at the time, is the most common way a backtest overstates performance. We guard against it at four levels.

1. **Design of the engine.** Strategies never see returns; they only produce positions. The engine alone lags them by a day.
2. **Causal features and train-only fitting.**
   - Every indicator at day *t* uses only data up to the close of *t*: trailing moving averages, past returns and rolling volatility. Nothing is centered or smoothed over future days.
   - Anything learned from data is learned **inside `fit()` from the training period only**. That covers model weights, feature standardization statistics, thresholds and volatility targets.
   - Prediction targets such as "is tomorrow's return positive?" are built only inside training, and the last training days, whose future is unknown, are dropped rather than mislabelled.
3. **Automated tests on every strategy** (182 tests, run on every code change). The key test is **truncation**: positions up to any date must be identical whether or not the data after that date exists. A strategy that peeks at the future fails it.
4. **An independent leakage audit** (`scripts/leakage_audit.py`) runs four checks on every strategy:
   - **truncation** at five dates
   - **an alternate future:** prices after a cut-off are replaced by a mirrored or random path, and positions before the cut-off must not change
   - **no hidden data access:** a strategy may not read any data file itself
   - **a placebo:** on 20 simulated random-walk price paths, a leak-free strategy cannot systematically beat buy-and-hold

   Two deliberately leaky "control" strategies are included to prove the checks work, and both are caught. **All 16 of our strategies and variants pass every check.**

### Development protocol and the single test
How the data was used matters as much as the code. Overfitting to the evaluation period is a subtler form of look-ahead bias.
- **Written selection rules.** Each strategy's parameter search and selection rule are recorded in its notebook (§4.1–4.6). The rules limit how far results could steer the choices, but they were not all written blind. Exploratory runs on train and validation shaped the moving-average design (§4.1), and the neural network and mean-reversion searches had deviations of their own (§4.2, §4.3).
- **Train to search, validation to choose.** Parameters were searched on train, often by walk-forward testing inside it. Each final search took only a few shortlisted candidates to validation. **Validation is still not a clean holdout:** besides the exploratory runs above, an early literature screen (Appendix) reported validation results for textbook versions of several strategies. Validation results should therefore be read as development results. Only the test period is out of sample.
- **One test run.** The 2022–2026 period was evaluated **exactly once**, with `python scripts/run_all.py --include-test`, after every strategy had been finalized and merged. Its output is committed unchanged, together with a log of the run. No parameter was changed afterwards. The same command was later repeated in a fresh copy of the repository, only to confirm that it reproduces the committed output.
