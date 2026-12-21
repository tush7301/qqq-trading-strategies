# QQQ Trading Strategies

Final project for **Finance and Structuring for DS**: developing and back-testing trading strategies on **QQQ (Invesco QQQ Trust, Nasdaq-100)**.

Five strategies and an equal-weight ensemble, run through one backtest engine and compared with buy-and-hold on train, validation and out-of-sample test periods.

**→ Plan, rules and timeline: [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)**

**→ Strategy research and literature screen: [`docs/STRATEGY_RESEARCH.md`](docs/STRATEGY_RESEARCH.md)** (`python scripts/screen_strategies.py`)

## Strategy slots

| Slot | Strategy | Owner | Issue | Build | Tune | Results | Report |
|---|---|---|---|---|---|---|---|
| — | Buy & hold (benchmark) | — | — | ✅ | — | — | — |
| 1 | [Moving-average crossover](src/qqq/strategies/moving_average.py) | Tushar Mittal | [#3](https://github.com/tush7301/qqq-trading-strategies/issues/3) | ✅ | ✅ [notebook](notebooks/01_moving_average/tuning.ipynb) | ✅ [v1–v3](results/strategies/ma_crossover/README.md) | ✅ [§4.1](report/sections/04_1_moving_average.md) |
| 2 | [Neural network](src/qqq/strategies/neural_net.py) | Akshat Bhandari | [#4](https://github.com/tush7301/qqq-trading-strategies/issues/4) | ✅ | ✅ [protocol](notebooks/02_neural_net/PROTOCOL.md) · [notebook](notebooks/02_neural_net/tuning.ipynb) | ✅ [v1–v2b](results/strategies/neural_net/README.md) | ✅ [§4.2](report/sections/04_2_neural_network.md) |
| 3 | [Mean reversion (RSI)](src/qqq/strategies/mean_reversion.py) | Aisha Ahmad | [#7](https://github.com/tush7301/qqq-trading-strategies/issues/7) | ✅ | ✅ [notebook](notebooks/03_mean_reversion/tuning_mean_reversion.ipynb) | ✅ [v1 / tuned](results/strategies/mean_reversion/) | ✅ [§4.3](report/sections/04_3_mean_reversion.md) |
| 4 | [Momentum / volatility targeting](src/qqq/strategies/momentum.py) | Prathamesh Patwardhan | [#8](https://github.com/tush7301/qqq-trading-strategies/issues/8) | ✅ | ✅ [notebook](notebooks/04_momentum_vol_target/tuning.ipynb) | ✅ [combined / momentum only](results/strategies/momentum_vol_target/) | ✅ [§4.4](report/sections/04_4_momentum.md) |
| 5 | [ML classifier (logistic / GBM)](src/qqq/strategies/ml_classifier.py) | Aneesh Pamula | [#9](https://github.com/tush7301/qqq-trading-strategies/issues/9) | ✅ | ✅ [notebook](notebooks/05_ml_classifier/tuning.ipynb) | ✅ [tuned](results/strategies/ml_classifier/tuned/) | ✅ [§4.5](report/sections/04_5_ml_classifier.md) |
| 6 | [Ensemble (equal weight of 1–5)](src/qqq/strategies/ensemble.py) | Tushar Mittal | [#23](https://github.com/tush7301/qqq-trading-strategies/pull/23) | ✅ | ✅ pre-registered, no tuning | ✅ [mean / vote](results/strategies/ensemble/) | ✅ [§4.6](report/sections/04_6_ensemble.md) |

✅ done · 🟡 in progress · ⬜ not started. **Build** = implemented, tests green, merged. **Tune** = parameters chosen on train/validation and set as defaults. **Results** = exported with `scripts/export_results.py`. **Report** = section in `report/sections/`.

### Final results
**Report: [`report/QQQ_Trading_Strategies_Report.pdf`](report/QQQ_Trading_Strategies_Report.pdf)** · full tables: [`results/final/`](results/final/)

Net of 5 bps costs; cash earns T-bills; Sharpe in excess of T-bills. The test period (2022-01-03 to 2026-10-30) was evaluated once, after every strategy was final.

| Strategy | Train Sharpe | Validation Sharpe | **Test Sharpe** | Test CAGR | Test max DD |
|---|---|---|---|---|---|
| 1 Moving-average crossover | 0.76 | 1.44 | 0.60 | **13.6%** | −19.2% |
| 2 Neural network | 0.72 | 1.53 | 0.52 | 12.7% | −26.5% |
| 3 Mean reversion | 0.58 | 0.64 | **0.66** | 12.4% | **−14.2%** |
| 4 Momentum + vol targeting | 0.71 | 1.09 | 0.51 | 10.1% | **−14.2%** |
| 5 ML classifier | 0.65 | **1.78** | 0.43 | 11.7% | −35.8% |
| 6 Ensemble (equal weight) | **0.79** | 1.52 | 0.61 | 12.6% | −17.0% |
| Buy & hold | 0.56 | 1.38 | 0.47 | 12.8% | −34.8% |

Train and validation figures were used to design the strategies; only the test period is out of sample. Sharpe differences are not statistically significant (report section 5.5).

## Quick start

```bash
git clone https://github.com/tush7301/qqq-trading-strategies.git && cd qqq-trading-strategies
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # 182 tests
python scripts/run_all.py       # leaderboard + charts for train & validation → results/
```

`run_all.py` without `--include-test` redraws two charts in `results/figures/` without the test period. Undo with `git restore results/figures`.

Then open `notebooks/00_quickstart.ipynb`. The core loop:

```python
from qqq.evaluate import evaluate, grid_search, check_no_lookahead
from qqq.strategies.moving_average import MovingAverageCrossover

evaluate(MovingAverageCrossover(20, 100))          # train + validation vs buy-and-hold
grid_search(MovingAverageCrossover, {"short_window": [10, 20, 50],
                                     "long_window": [100, 200]})   # ranked on train Sharpe
check_no_lookahead(MovingAverageCrossover())
```

## The three rules
1. `position[t]` may only use data up to the **close of day t**. Don't shift it; the engine trades it from t to t+1.
2. Fit on **train**, choose on **validation**. The **test** period (2022–2026) was opened once, in the final run.
3. Work in your own strategy file and notebook folder, open PRs to `main`, and keep CI green.

## Layout
```
data/raw/QQQ.csv          2005-01-03 → 2026-10-30 daily OHLCV + AdjClose (see data/README.md)
src/qqq/config.py         periods, costs (5 bps), seed, paths
src/qqq/data.py           load_prices(), split()
src/qqq/features.py       causal indicators + lagged OHLC features
src/qqq/backtest.py       run_backtest(), trade_stats()
src/qqq/metrics.py        compute_metrics(), bootstrap CI, t-test
src/qqq/evaluate.py       evaluate(), grid_search(), check_no_lookahead()
src/qqq/reporting.py      leaderboard tables + charts
src/qqq/strategies/       base.py (contract), _template.py, 5 strategy slots
scripts/run_all.py        bake-off: all strategies → results/
tests/                    engine/metric/feature tests + per-strategy contract & look-ahead tests
results/                  generated: positions, metrics/leaderboards, figures
report/                   outline + sections for the final report
docs/                     plan, weekly progress emails
```
