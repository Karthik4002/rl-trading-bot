# Extended-data walk-forward (Dr. Dong's request, Nov 19 meeting)

Written on 11/29/26, before running. It will not be changed after seeing results.

- Everything is the same as walkforward_design.md: 8 folds, test years 2018-2025, frozen settings (PPO, 100,000 steps, penalty 0.001, 0.1% cost), PPO and A2C, 5 seeds, same baselines, same report.
- The only change: training starts at each stock's first trading day. SPY from 1993-01-29 and AAPL from 1980-12-12 (before: 2010).
- Feature scaling is still learned on each fold's training years only.
- Training stays at 100,000 steps, so each training year is seen fewer times than before.
- Results are saved separately in results_full and models_full. The original 2010 results are kept for comparison.