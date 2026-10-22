"""Baseline strategies and a cost-aware backtester.

Timing convention (no look-ahead):
  * a signal computed from data up to the close of day t sets the target position
  * that position earns the return from close t to close t+1
  * costs = COST * |change in position|, charged on the day the position changes
"""
import numpy as np
import pandas as pd

from . import config


def backtest(signal: pd.Series, close: pd.Series, cost: float = config.COST):
    """signal: target position (0 or 1) decided at close t. Returns (net_returns, position_held)."""
    asset_ret = close.pct_change()
    pos = signal.reindex(close.index).shift(1).fillna(0.0)  # position held during day t
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    net = pos * asset_ret - turnover * cost
    return net.iloc[1:], pos.iloc[1:]


def buy_and_hold_signal(close: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=close.index)


def sma_crossover_signal(close: pd.Series, fast: int = config.SMA_FAST, slow: int = config.SMA_SLOW) -> pd.Series:
    sig = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float)
    sig[close.rolling(slow).mean().isna()] = 0.0
    return sig


def random_signal(close: pd.Series, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.integers(0, 2, len(close)).astype(float), index=close.index)
