"""First PPO test run (a "smoke test").

It trains a PPO agent on the TRAIN years and checks it on the VALIDATION years.
It never touches the test years.

Run:  python -m src.train_ppo                (short run, 20,000 steps)
      python -m src.train_ppo SPY 50000      (pick the stock and the number of steps)
"""
import sys

import pandas as pd
from stable_baselines3 import PPO

from . import config
from .env import TradingEnv, load_split
from .metrics import compute_metrics


def play(df, choose_action):
    """Run one pass over the data. choose_action(obs) gives 0 or 1. Returns net returns and positions."""
    env = TradingEnv(df)
    obs, info = env.reset(seed=0)
    returns, positions = [], []
    done = False
    while not done:
        obs, reward, done, truncated, info = env.step(choose_action(obs))
        returns.append(reward)
        positions.append(info["position"])
    dates = df.index[env.window:]  # each step earns the return of the next day
    return pd.Series(returns, index=dates), pd.Series(positions, index=dates)


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else config.TICKERS[0]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20_000
    seed = config.RL_SEEDS[0]

    train_df = load_split(ticker, "train")
    val_df = load_split(ticker, "val")

    print(f"Training PPO on {ticker} train years ({len(train_df)} days) for {steps} steps ...")
    model = PPO("MlpPolicy", TradingEnv(train_df), seed=seed, verbose=0, device="cpu")
    model.learn(total_timesteps=steps)

    rows = []
    strategies = {
        "ppo": lambda obs: int(model.predict(obs, deterministic=True)[0]),
        "buy_and_hold": lambda obs: 1,
        "always_flat": lambda obs: 0,
    }
    for name, choose in strategies.items():
        net, pos = play(val_df, choose)
        rows.append({"strategy": name, **compute_metrics(net, pos)})

    table = pd.DataFrame(rows)
    print(f"\nVALIDATION YEARS ({ticker}) -- this is only a smoke test, not a result to report\n")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
