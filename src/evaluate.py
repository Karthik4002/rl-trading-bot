"""Run any strategy through the trading environment.

Why: the RL agent and the baselines must be judged on EXACTLY the same days.
So every strategy (buy-and-hold, SMA, random, RL) is run through the same environment here.
"""
import os

import numpy as np
import pandas as pd

from . import config
from .baselines import sma_crossover_signal
from .env import TradingEnv, load_split
from .metrics import compute_metrics


def run_policy(df, choose_action, window=5, cost=config.COST):
    """Play one pass over df. choose_action(obs, date) must return 0 (stay out) or 1 (be invested).

    Returns the daily net returns and the daily positions, both indexed by date.
    """
    env = TradingEnv(df, cost=cost, window=window)
    obs, info = env.reset(seed=0)
    returns, positions = [], []
    done = False
    while not done:
        date = df.index[env.t]  # today's date: the decision is made at today's close
        obs, reward, done, truncated, info = env.step(choose_action(obs, date))
        returns.append(info["net_return"])
        positions.append(info["position"])
    dates = df.index[window:]  # each step earns the return of the NEXT day
    return pd.Series(returns, index=dates), pd.Series(positions, index=dates)


def load_full(ticker):
    path = os.path.join(config.PROCESSED_DIR, f"{ticker}_features.csv")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def baseline_results(ticker, split, window=5):
    """Run the baselines on one split. Returns (metrics by name, daily net returns by name)."""
    full = load_full(ticker)
    df = load_split(ticker, split)

    # The SMA needs 200 days of history, so we compute it on the full price series
    sma = sma_crossover_signal(full["Close"])

    strategies = {
        "buy_and_hold": lambda obs, date: 1,
        "sma_50_200": lambda obs, date: int(sma.loc[date]),
        "always_flat": lambda obs, date: 0,
    }
    metrics, curves = {}, {}
    for name, choose in strategies.items():
        net, pos = run_policy(df, choose, window)
        metrics[name] = compute_metrics(net, pos)
        curves[name] = net

    # Random trading: average the metrics over many seeds
    per_seed = []
    for s in range(config.RANDOM_SEEDS):
        rng = np.random.default_rng(s)
        net, pos = run_policy(df, lambda obs, date: int(rng.integers(0, 2)), window)
        per_seed.append(compute_metrics(net, pos))
    metrics[f"random_mean_{config.RANDOM_SEEDS}_seeds"] = pd.DataFrame(per_seed).mean().to_dict()
    return metrics, curves
