## 2. Historical data

### Sources
| Series | Source | Range | Use |
|---|---|---|---|
| **QQQ** daily Open, High, Low, Close, adjusted close, Volume | Yahoo Finance (`yfinance`, unadjusted download) | 3 Jan 2005 – 30 Oct 2026, **5,492 trading days** | Prices for every strategy and the benchmark |
| **13-week US Treasury bill yield** (`^IRX`) | Yahoo Finance | Dec 2004 – Oct 2026 | Interest earned on cash; risk-free rate for the Sharpe ratio |

Both files are committed to the repository (`data/raw/QQQ.csv`, `data/raw/IRX.csv`) and are the single source for every number in this report. They can be re-downloaded with `python -m qqq.data`, but Yahoo occasionally revises historical dividends, so the committed files take precedence. The data has no missing values. Full details are in `data/README.md`.

### Preparation
- **Total returns.** All returns are computed from the **dividend-adjusted close**, so they include QQQ's dividends (about 0.75% a year over the sample). The raw Open/High/Low/Close prices are split-adjusted only. Where a strategy uses them (the neural network's intraday features), they are rescaled by the same adjustment factor so that every input is on a consistent basis.
- **Scale-free features.** All indicators are ratios or returns rather than price levels (for example price ÷ moving average, or RSI). This matters because QQQ rose from about $34 to $690 (adjusted) over the sample, and models trained on price levels would not transfer from one period to the next.
- **Risk-free rate.** The T-bill yield (an annual percentage) is converted to a daily return, (1 + *y*/100)^(1/252) − 1. On each day the rate *known at the previous close* is applied.

### Sample split
The sample is divided **chronologically** into three non-overlapping periods. Shuffling or random splits are never used, because they would let a model learn from the future.

| Period | Dates | Trading days | Role | Market conditions |
|---|---|---|---|---|
| **Train** | 3 Jan 2005 – 31 Dec 2018 | 3,523 | Fit models and search parameters | 2008 financial crisis (−53%), 2011 and Q4 2018 sell-offs, long bull market from 2009 |
| **Validation** | 2 Jan 2019 – 31 Dec 2021 | 757 | Choose among a few shortlisted settings | Strong bull market interrupted by the fast COVID crash (−28% in five weeks) |
| **Test** | 3 Jan 2022 – 30 Oct 2026 | 1,212 | **Evaluated once**, at the end | 2022 rate-driven bear market (−35%), then the 2023–24 rally and the April 2025 tariff shock |

Each strategy's parameters were chosen using train and validation data only. The test period was opened a single time, after all six strategies had been finalized and merged (Section 5).

### Characteristics of QQQ returns
**Table 2.1: Buy-and-hold QQQ by period** (daily total returns; 5 bps entry cost)

| | Mean daily | Std daily | Ann. mean | Ann. volatility | CAGR | Max drawdown | Up days | Avg. T-bill yield |
|---|---|---|---|---|---|---|---|---|
| Train | 0.050% | 1.27% | 12.6% | 20.2% | 11.1% | −53.4% | 54.8% | 1.2% |
| Validation | 0.140% | 1.57% | 35.3% | 24.9% | 37.9% | −28.6% | 59.8% | 0.8% |
| Test | 0.059% | 1.46% | 14.7% | 23.2% | 12.8% | −34.8% | 54.0% | 4.0% |

Three features of the data shape the results in later sections.

1. **The periods are very different.** Validation was an exceptional bull market, returning 37.9% a year, about three times the long-run average. Any strategy that steps out of the market looks weak there, so validation has limited power to separate strategies. Train and test each contain a deep bear market.
2. **Returns are fat-tailed and volatility clusters.** Daily returns have an excess kurtosis of about 7.6. There were 23 days with moves beyond four standard deviations, where a normal distribution would predict fewer than one. The largest moves come in bursts: the best and worst days of each period sit within days of each other (13 and 15 October 2008, 13 and 16 March 2020, 4 and 9 April 2025). This clustering is why volatility-based position sizing helps (§4.1, §4.4).
3. **Interest rates changed the value of cash.** T-bills paid close to 0% from 2009 to 2015 and again in 2020–21, but about 4–5% for most of the test period. A strategy that holds cash earns noticeably more in the test period than in validation. Our engine accounts for this (Section 3).
