"""Safety checks for the trading environment.

Run from the repo root:  python tests/test_env.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gymnasium.utils.env_checker import check_env

from src import config
from src.baselines import backtest, buy_and_hold_signal
from src.data import clean, make_synthetic
from src.env import TradingEnv
from src.features import Normalizer, build_features


def make_df():
    """Fake prices -> features -> scaled features + Close (same shape as the real saved files)."""
    prices = clean(make_synthetic("ENVTEST"))[0]
    feats = build_features(prices)
    scaled = Normalizer().fit(feats.loc[:"2020-12-31"]).transform(feats)
    return scaled.join(prices["Close"])


def run(env, actions):
    obs, info = env.reset(seed=0)
    rewards = []
    for a in actions:
        obs, reward, done, truncated, info = env.step(a)
        rewards.append(reward)
        if done:
            break
    return np.array(rewards), info


def test_gymnasium_accepts_the_environment():
    check_env(TradingEnv(make_df()))


def test_always_flat_earns_nothing():
    env = TradingEnv(make_df())
    rewards, info = run(env, [0] * 10_000)
    assert np.allclose(rewards, 0.0)
    assert info["equity"] == 1.0


def test_always_long_matches_buy_and_hold_baseline():
    df = make_df()
    env = TradingEnv(df, window=1)
    rewards, info = run(env, [1] * 10_000)
    net, _ = backtest(buy_and_hold_signal(df["Close"]), df["Close"])
    assert abs(info["equity"] - (1 + net).prod()) < 1e-9, (info["equity"], (1 + net).prod())


def test_cost_is_charged_only_when_position_changes():
    df = make_df()
    env = TradingEnv(df, window=1)
    # flip every day: every step pays the cost
    rewards_flip, _ = run(env, [1, 0] * 200)
    price_change = df["Close"].pct_change().shift(-1).to_numpy()[:400]
    expected = np.array([a * p - config.COST for a, p in zip([1, 0] * 200, price_change)])
    assert np.allclose(rewards_flip, expected)
    # stay long: only the first step pays the cost
    env2 = TradingEnv(df, window=1)
    rewards_hold, _ = run(env2, [1] * 50)
    expected_hold = df["Close"].pct_change().shift(-1).to_numpy()[:50].copy()
    expected_hold[0] -= config.COST
    assert np.allclose(rewards_hold, expected_hold)


def test_observation_never_uses_future_data():
    df = make_df()
    df_changed = df.copy()
    df_changed.iloc[30:, :] = df_changed.iloc[30:, :] * 3.0  # change everything after row 30
    env_a, env_b = TradingEnv(df, window=5), TradingEnv(df_changed, window=5)
    obs_a, _ = env_a.reset(seed=0)
    obs_b, _ = env_b.reset(seed=0)
    for _ in range(20):  # stay well before row 30
        obs_a, *_ = env_a.step(1)
        obs_b, *_ = env_b.step(1)
        assert np.array_equal(obs_a, obs_b)


def test_observation_has_the_expected_size():
    env = TradingEnv(make_df(), window=5)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (5 * 10 + 1,)


def test_trade_penalty_changes_the_reward_but_not_the_true_return():
    df = make_df()
    rewards_a, info_a = run(TradingEnv(df, window=1, trade_penalty=0.0), [1, 0] * 100)
    rewards_b, info_b = run(TradingEnv(df, window=1, trade_penalty=0.01), [1, 0] * 100)
    assert np.allclose(rewards_a - rewards_b, 0.01)       # every step flips, so every step pays the penalty
    assert abs(info_a["equity"] - info_b["equity"]) < 1e-12  # the true result is the same


def test_every_strategy_is_judged_on_the_same_days():
    from src.evaluate import run_policy
    df = make_df()
    net_long, _ = run_policy(df, lambda obs, date: 1)
    net_flat, _ = run_policy(df, lambda obs, date: 0)
    assert net_long.index.equals(net_flat.index)
    assert net_long.index[0] == df.index[5]
    assert net_long.index[-1] == df.index[-1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
