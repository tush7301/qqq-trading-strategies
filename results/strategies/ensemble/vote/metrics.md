### ensemble - vote

Params: `{"method": "vote", "min_votes": 3, "members": ["ma_crossover", "neural_net", "mean_reversion", "momentum_vol_target", "ml_classifier"]}`  
Costs: 5 bps one-way. Periods: train <= 2018-12-31, validation 2019-01-01 .. 2021-12-31.

|                           | Mean daily ret   | Std daily ret   | Ann. mean ret   | CAGR   | Ann. vol   |   Sharpe |   Sortino | Cum. ret   | Max DD   |   Calmar | Hit rate   | Exposure   |   # trades |   Turnover/yr |
|:--------------------------|:-----------------|:----------------|:----------------|:-------|:-----------|---------:|----------:|:-----------|:---------|---------:|:-----------|:-----------|-----------:|--------------:|
| vote · train              | 0.057%           | 1.149%          | 14.4%           | 13.6%  | 18.2%      |     0.73 |      1.05 | 497.5%     | -37.0%   |     0.37 | 60.0%      | 88.1%      |         62 |          4.43 |
| buy_and_hold · train      | 0.050%           | 1.274%          | 12.6%           | 11.1%  | 20.2%      |     0.56 |      0.8  | 337.9%     | -53.4%   |     0.21 | 55.2%      | 100.0%     |          1 |          0.07 |
| vote · validation         | 0.103%           | 1.347%          | 25.9%           | 26.6%  | 21.4%      |     1.17 |      1.59 | 103.1%     | -32.7%   |     0.81 | 59.9%      | 96.6%      |          9 |          3    |
| buy_and_hold · validation | 0.140%           | 1.569%          | 35.3%           | 37.9%  | 24.9%      |     1.38 |      1.96 | 162.8%     | -28.6%   |     1.33 | 59.9%      | 100.0%     |          0 |          0    |
