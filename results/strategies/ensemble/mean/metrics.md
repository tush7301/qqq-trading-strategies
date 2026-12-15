### ensemble - mean

Params: `{"method": "mean", "min_votes": 3, "members": ["ma_crossover", "neural_net", "mean_reversion", "momentum_vol_target", "ml_classifier"]}`  
Costs: 5 bps one-way. Periods: train <= 2018-12-31, validation 2019-01-01 .. 2021-12-31.

|                           | Mean daily ret   | Std daily ret   | Ann. mean ret   | CAGR   | Ann. vol   |   Sharpe |   Sortino | Cum. ret   | Max DD   |   Calmar | Hit rate   | Exposure   |   # trades |   Turnover/yr |
|:--------------------------|:-----------------|:----------------|:----------------|:-------|:-----------|---------:|----------:|:-----------|:---------|---------:|:-----------|:-----------|-----------:|--------------:|
| mean · train              | 0.045%           | 0.814%          | 11.4%           | 11.1%  | 12.9%      |     0.79 |      1.12 | 335.2%     | -26.9%   |     0.41 | 56.7%      | 68.2%      |       1451 |          5.76 |
| buy_and_hold · train      | 0.050%           | 1.274%          | 12.6%           | 11.1%  | 20.2%      |     0.56 |      0.8  | 337.9%     | -53.4%   |     0.21 | 55.2%      | 100.0%     |          1 |          0.07 |
| mean · validation         | 0.084%           | 0.841%          | 21.2%           | 22.5%  | 13.4%      |     1.52 |      2.12 | 83.8%      | -11.1%   |     2.02 | 60.0%      | 66.4%      |        473 |          5.15 |
| buy_and_hold · validation | 0.140%           | 1.569%          | 35.3%           | 37.9%  | 24.9%      |     1.38 |      1.96 | 162.8%     | -28.6%   |     1.33 | 59.9%      | 100.0%     |          0 |          0    |
