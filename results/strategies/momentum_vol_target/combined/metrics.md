### momentum_vol_target - combined

Params: `{"lookback": 126, "skip": 0, "target_vol": 0.15, "vol_window": 20, "allow_short": false, "mode": "combined"}`  
Costs: 5 bps one-way. Periods: train <= 2018-12-31, validation 2019-01-01 .. 2021-12-31.

|                           | Mean daily ret   | Std daily ret   | Ann. mean ret   | CAGR   | Ann. vol   |   Sharpe |   Sortino | Cum. ret   | Max DD   |   Calmar | Hit rate   | Exposure   |   # trades |   Turnover/yr |
|:--------------------------|:-----------------|:----------------|:----------------|:-------|:-----------|---------:|----------:|:-----------|:---------|---------:|:-----------|:-----------|-----------:|--------------:|
| combined · train          | 0.038%           | 0.747%          | 9.6%            | 9.3%   | 11.9%      |     0.71 |      0.98 | 247.3%     | -18.3%   |     0.51 | 64.8%      | 69.4%      |       1226 |          7.07 |
| buy_and_hold · train      | 0.050%           | 1.274%          | 12.6%           | 11.1%  | 20.2%      |     0.56 |      0.8  | 337.9%     | -53.4%   |     0.21 | 55.2%      | 100.0%     |          1 |          0.07 |
| combined · validation     | 0.065%           | 0.903%          | 16.5%           | 16.7%  | 14.3%      |     1.09 |      1.47 | 58.9%      | -14.7%   |     1.14 | 62.0%      | 71.0%      |        442 |          5.34 |
| buy_and_hold · validation | 0.140%           | 1.569%          | 35.3%           | 37.9%  | 24.9%      |     1.38 |      1.96 | 162.8%     | -28.6%   |     1.33 | 59.9%      | 100.0%     |          0 |          0    |
