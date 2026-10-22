# RL Trading Bot (Research Project)

Compare a reinforcement-learning trading agent against simple baselines on SPY and AAPL.

## Scope (decided Oct 2026)
- Stocks: SPY, AAPL (daily prices, 2010-2025, Yahoo Finance)
- Split by date: train 2010-2020, validation 2021-2022, test 2023-2025
- Baselines: buy-and-hold, SMA 50/200 crossover, random trading
- RL: PPO and A2C (Stable-Baselines3), actions: flat or long
- Cost: 0.1% per trade
- Metrics: total return, yearly return, Sharpe, max drawdown, turnover
- 5 random seeds for RL. Test data is used ONE time at the end.

## How to run
```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data                 # 1. download + clean + check data
python tests/test_sanity.py        # 2. safety checks (all should say PASS)
python -m src.run_baselines        # 3. baseline results + plot
```
Results appear in `results/`.

## What each file does
- `src/config.py`   all settings in one place
- `src/data.py`     download, clean, check, split by date
- `src/features.py` indicators (returns, SMA, EMA, MACD, RSI, volatility) + normalization from training data only
- `src/baselines.py` the 3 simple strategies and the backtest (position set today earns tomorrow's return)
- `src/metrics.py`  return, Sharpe, drawdown, turnover
- `src/run_baselines.py` runs everything, saves a table and a plot
- `tests/test_sanity.py` checks for look-ahead mistakes, overlapping splits, and wrong math

## Rules
1. Never tune anything on the test set.
2. Normalization numbers come from the training set only.
3. Report mean and standard deviation over 5 seeds for RL.
