## Appendix A. Data, code and reproducibility

All data and code are in the project repository. Every table and figure in this report can be regenerated from the committed data with the commands below.

### Reproducing the results
```bash
git clone https://github.com/tush7301/qqq-trading-strategies.git
cd qqq-trading-strategies
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                 # 182 tests: engine, metrics, every strategy, no look-ahead
python scripts/leakage_audit.py        # independent look-ahead audit of every strategy
python scripts/run_all.py              # all strategies, train + validation
python scripts/run_all.py --include-test   # the final run (already done once; output in results/)
python scripts/final_tables.py         # Section 5 tables from the saved final-run positions
python scripts/build_report.py         # this report (needs Google Chrome)
```
Running `run_all.py` without `--include-test` redraws two charts in `results/figures/` without the test period; `git restore results/figures` brings back the final versions. Results are deterministic: every random element (neural-network initialization, bootstrap resampling) uses a fixed seed, so reruns reproduce every number reported here.

### Code map
| Path | Contents |
|---|---|
| `data/raw/QQQ.csv`, `data/raw/IRX.csv` | Historical data (Section 2); `data/README.md` documents both |
| `src/qqq/config.py` | Sample periods, costs, seed |
| `src/qqq/data.py` | Data loading, period split, T-bill rate |
| `src/qqq/features.py` | Technical indicators, all computed from past data only |
| `src/qqq/backtest.py` | Backtest engine: one-day lag, costs, interest on cash (Section 3) |
| `src/qqq/metrics.py` | Performance measures and bootstrap confidence intervals |
| `src/qqq/evaluate.py` | Helpers: evaluate, grid search, look-ahead check |
| `src/qqq/strategies/` | One file per strategy: `moving_average.py`, `neural_net.py`, `mean_reversion.py`, `momentum.py`, `ml_classifier.py`, `ensemble.py` |
| `tests/` | Automated tests, including truncation (no look-ahead) tests for every strategy |
| `notebooks/0X_*/` | Parameter search and selection for each strategy, with the selection procedure |
| `scripts/` | `run_all.py` (backtest all), `export_results.py`, `final_tables.py`, `leakage_audit.py`, `screen_strategies.py` |
| `results/strategies/` | Development-period results for each strategy and version |
| `results/final/`, `results/metrics/`, `results/figures/` | Output of the single final run, including the test period |
| `docs/STRATEGY_RESEARCH.md` | Literature review and screen of strategy families on QQQ |
| `docs/NEURAL_NETWORK_RESEARCH.md` | Literature review for the neural network |

### Literature screen
Early in the project, after the moving-average strategy was built, we reviewed the evidence on each family of strategies for a single equity index and screened textbook versions on our data (`docs/STRATEGY_RESEARCH.md`, reproducible with `scripts/screen_strategies.py`). It covers the training and validation periods only. Its main findings:
- Volatility management was the one consistent edge.
- Predicting next-day direction from past prices was close to a coin flip.
- Calendar effects such as turn-of-the-month were weak.
