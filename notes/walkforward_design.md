# Walk-forward evaluation design

Written on 2026-11-15, before running any walk-forward experiment. Suggested by Dr. Dong (email of 2026-11-13).
This design will not be changed after seeing results.

## Folds
| Fold | Train | Validate | Test |
|---|---|---|---|
| 1 | 2010-2016 | 2017 | 2018 |
| 2 | 2010-2017 | 2018 | 2019 |
| 3 | 2010-2018 | 2019 | 2020 |
| 4 | 2010-2019 | 2020 | 2021 |
| 5 | 2010-2020 | 2021 | 2022 |
| 6 | 2010-2021 | 2022 | 2023 |
| 7 | 2010-2022 | 2023 | 2024 |
| 8 | 2010-2023 | 2024 | 2025 |

## Fixed rules
- Stocks: SPY and AAPL. Algorithms: PPO and A2C. Seeds: 0, 1, 2, 3, 4.
- Settings are the frozen ones from config_frozen.json (100,000 steps, trade penalty 0.001, window 5, 0.1% cost). No re-tuning per fold.
- For each fold, feature scaling is learned again from that fold's training years only.
- The validation year is recorded but not used to change any setting.
- Each fold's test year is evaluated once per run. No run is repeated or dropped after seeing results.
- Baselines on the same days: buy-and-hold, 50/200-day moving average, always flat, random trading (mean of 100 seeds).

## What is reported
- For each fold's test year: return, Sharpe ratio, maximum drawdown and number of trades for PPO, A2C and every baseline; RL as the mean over 5 seeds with the spread across seeds.
- Across folds: in how many of the 8 folds PPO (and A2C) beats buy-and-hold and the moving average, and an exact two-sided Wilcoxon signed-rank test on the paired per-fold return differences.

## Known limitations to state in the report
- The trade penalty (0.001) was chosen on 2021-2022, which are the test years of folds 4 and 5.
- Baseline results on 2023-2025 were shown in the first check-in (Oct 29), although no model choices were based on them.
