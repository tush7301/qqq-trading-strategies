### Sharpe rank among the six strategies (beats buy-and-hold Sharpe?)

|                            | train   | validation   | test    |
|:---------------------------|:--------|:-------------|:--------|
| 1 Moving-average crossover | 2 (yes) | 4 (yes)      | 3 (yes) |
| 2 Neural network           | 3 (yes) | 2 (yes)      | 4 (yes) |
| 3 Mean reversion (RSI)     | 6 (yes) | 6 (no)       | 1 (yes) |
| 4 Momentum + vol targeting | 4 (yes) | 5 (no)       | 5 (yes) |
| 5 ML classifier            | 5 (yes) | 1 (yes)      | 6 (no)  |
| 6 Ensemble (equal weight)  | 1 (yes) | 3 (yes)      | 2 (yes) |
