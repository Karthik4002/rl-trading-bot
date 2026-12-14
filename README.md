# RL Trading Bot: Can Reinforcement Learning Beat Simple Trading Rules?

A reinforcement learning (RL) trading agent tested fairly against simple strategies on SPY and AAPL, with trading costs, five random seeds and an eight-year walk-forward evaluation.

Independent study project (CSIT 696, Montclair State University, Fall 2026), supervised by Dr. Boxiang Dong. The full report is in [`report/`](report/).

## Main result

Tested fairly, the RL agent did **not** beat buy-and-hold. It lost much less in falling years (2018, 2022) but earned less in most rising years, and performed about as well as a 50/200-day moving-average rule.

| Asset | PPO beat buy-and-hold | Avg. yearly difference | PPO beat moving average |
|---|---|---|---|
| SPY | 2 of 8 years | -2.6 points | 4 of 8 years |
| AAPL | 3 of 8 years | -8.3 points | 6 of 8 years |

In 2022, PPO lost 2.1% on SPY while buy-and-hold lost 16.7%.

![SPY results](report/chart_SPY.png)

## How it works

- **Data:** daily adjusted prices from Yahoo Finance (SPY from 1993, AAPL from 1980).
- **Features:** 10 technical indicators (returns, moving averages, MACD, RSI, volatility), scaled using training years only.
- **Environment:** each day the agent chooses to be invested or in cash. A decision at today's close earns tomorrow's return. Every position change costs 0.1%.
- **Agents:** PPO and A2C from Stable-Baselines3, 100,000 training steps, 5 random seeds each.
- **Baselines:** buy-and-hold, 50/200-day moving-average crossover, always in cash, random trading. All run through the same environment on the same days.
- **Evaluation:** walk-forward over 8 test years (2018 to 2025). Each year is tested by a model trained only on earlier years. Settings were frozen before testing, and each experiment design was committed to git before it was run.

## Project structure

```
src/          code: data, features, environment, training, baselines, evaluation
tests/        sanity checks for look-ahead mistakes and metric math
notes/        experiment designs (written before each run) and paper notes
results/      first-phase results (training data from 2010)
results_full/ final walk-forward results (full price history)
report/       final report
config_frozen.json   the frozen settings used for every test
```

## How to run

```
python -m venv .venv
.venv\Scripts\activate             # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Use the full price history (PowerShell):

```
$env:RL_START = "1980-01-01"
$env:RL_DATA_ROOT = "data_full"
$env:RL_RESULTS_ROOT = "results_full"
$env:RL_MODELS_ROOT = "models_full"
```

Then:

```
python -m src.data                      # download and check the data
python -m src.walkforward ppo SPY       # train and test PPO on SPY (40 runs)
python -m src.walkforward_summary SPY   # tables, chart and statistical test
```

Replace `ppo` with `a2c` and `SPY` with `AAPL` for the other runs. Each run takes about 2 minutes on a laptop CPU.

## Limitations

Only two assets, daily data, all-in or all-cash positions, a fixed 0.1% cost, and default hyperparameters. See the report for details.

## Tools

Python, pandas, NumPy, Matplotlib, Gymnasium, Stable-Baselines3, PyTorch, yfinance.
