### momentum_vol_target - momentum_only

Params: `{"lookback": 126, "skip": 0, "target_vol": null, "vol_window": 20, "allow_short": false, "mode": "momentum"}`  
Costs: 5 bps one-way. Periods: train <= 2018-12-31, validation 2019-01-01 .. 2021-12-31.

|                            | Mean daily ret   | Std daily ret   | Ann. mean ret   | CAGR   | Ann. vol   |   Sharpe |   Sortino | Cum. ret   | Max DD   |   Calmar | Hit rate   | Exposure   |   # trades |   Turnover/yr |
|:---------------------------|:-----------------|:----------------|:----------------|:-------|:-----------|---------:|----------:|:-----------|:---------|---------:|:-----------|:-----------|-----------:|--------------:|
| momentum_only · train      | 0.042%           | 0.874%          | 10.6%           | 10.1%  | 13.9%      |     0.68 |      0.95 | 286.1%     | -23.3%   |     0.43 | 64.8%      | 76.6%      |         96 |          6.87 |
| buy_and_hold · train       | 0.050%           | 1.274%          | 12.6%           | 11.1%  | 20.2%      |     0.56 |      0.8  | 337.9%     | -53.4%   |     0.21 | 55.2%      | 100.0%     |          1 |          0.07 |
| momentum_only · validation | 0.082%           | 1.331%          | 20.7%           | 20.3%  | 21.1%      |     0.94 |      1.27 | 74.1%      | -32.7%   |     0.62 | 62.0%      | 89.7%      |         11 |          3.66 |
| buy_and_hold · validation  | 0.140%           | 1.569%          | 35.3%           | 37.9%  | 24.9%      |     1.38 |      1.96 | 162.8%     | -28.6%   |     1.33 | 59.9%      | 100.0%     |          0 |          0    |
