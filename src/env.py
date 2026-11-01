"""A simple trading environment for reinforcement learning (Gymnasium).

How it works, in plain words:
  * Each day the agent sees the last few days of features and its current position.
  * The agent picks an action:  0 = stay out of the market (flat),  1 = be invested (long).
  * The position chosen at the close of day t earns the price change from day t to day t+1.
  * Every time the position changes, a trading cost is taken off.
  * Reward each day = the net return of that day (after cost).

This uses the same timing rule as the baselines, so the results can be compared fairly.
"""
import os

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from . import config
from .data import split_by_date
from .features import FEATURE_COLUMNS


def load_split(ticker, split):
    """Load the saved features for one stock and return one part: 'train', 'val' or 'test'."""
    path = os.path.join(config.PROCESSED_DIR, f"{ticker}_features.csv")
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return split_by_date(df)[split]


class TradingEnv(gym.Env):
    def __init__(self, df, cost=config.COST, window=5, trade_penalty=0.0):
        super().__init__()
        # trade_penalty is an extra charge on the TRAINING reward only. It teaches the agent
        # not to trade too often. It never changes the true return (equity) that we report.
        self.trade_penalty = trade_penalty
        self.features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        self.close = df["Close"].to_numpy(dtype=np.float64)
        self.cost = cost
        self.window = window  # how many past days the agent can see

        self.action_space = spaces.Discrete(2)  # 0 = flat, 1 = long
        n_numbers = window * len(FEATURE_COLUMNS) + 1  # features of each day + current position
        # Features are scaled and clipped to between -5 and 5, and position is 0 or 1
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(n_numbers,), dtype=np.float32)

    def _get_obs(self):
        # Only rows up to today (self.t) are used, never the future.
        first = self.t - self.window + 1
        past = self.features[first:self.t + 1].flatten()
        return np.append(past, self.position).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.window - 1  # first day that has a full window of history
        self.position = 0.0       # start out of the market
        self.equity = 1.0         # growth of $1
        return self._get_obs(), {"equity": self.equity, "position": self.position}

    def step(self, action):
        new_position = float(action)

        # Cost is paid only when the position changes
        trade_cost = self.cost * abs(new_position - self.position)

        # The position earns the price change from today's close to tomorrow's close
        price_change = self.close[self.t + 1] / self.close[self.t] - 1.0
        net_return = new_position * price_change - trade_cost            # the TRUE return after cost
        reward = net_return - self.trade_penalty * abs(new_position - self.position)  # what the agent learns from

        self.equity *= 1.0 + net_return
        self.position = new_position
        self.t += 1

        terminated = self.t >= len(self.close) - 1  # reached the last day
        info = {"equity": self.equity, "position": self.position, "net_return": net_return}
        return self._get_obs(), reward, terminated, False, info
