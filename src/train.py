"""Train an RL agent for several seeds. Train on the TRAIN years, check on the VALIDATION years.
The test years are never touched here.

Run (algo, ticker, steps, trade_penalty, seeds):
    python -m src.train ppo SPY 100000 0.001            all 5 seeds
    python -m src.train a2c SPY 100000 0.001            all 5 seeds with A2C
    python -m src.train ppo SPY 100000 0.001 0          only seed 0 (a quick check)

Results are added to results/rl_results.csv. Models go to the models folder.
"""
import os
import sys
import time

import pandas as pd
from stable_baselines3 import A2C, PPO

from . import config
from .env import TradingEnv, load_split
from .evaluate import run_policy
from .metrics import compute_metrics

ALGOS = {"ppo": PPO, "a2c": A2C}
WINDOW = 5


def main():
    algo = sys.argv[1].lower() if len(sys.argv) > 1 else "ppo"
    ticker = sys.argv[2] if len(sys.argv) > 2 else "SPY"
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
    penalty = float(sys.argv[4]) if len(sys.argv) > 4 else 0.001
    seeds = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else config.RL_SEEDS

    train_df = load_split(ticker, "train")
    val_df = load_split(ticker, "val")

    os.makedirs(config.MODELS_ROOT, exist_ok=True)
    os.makedirs(config.CURVES_DIR, exist_ok=True)
    results_path = os.path.join(config.RESULTS_ROOT, "rl_results.csv")

    for seed in seeds:
        start = time.time()
        name = f"{algo}_{ticker}_st{steps}_pen{penalty:g}_seed{seed}"
        print(f"[{name}] training ...", flush=True)

        env = TradingEnv(train_df, window=WINDOW, trade_penalty=penalty)
        model = ALGOS[algo]("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
        model.learn(total_timesteps=steps)
        model.save(os.path.join(config.MODELS_ROOT, name))

        # Check on the validation years (true returns after cost, no penalty)
        net, pos = run_policy(val_df, lambda obs, date: int(model.predict(obs, deterministic=True)[0]), WINDOW)
        metrics = compute_metrics(net, pos)

        net.rename("net_return").to_csv(os.path.join(config.CURVES_DIR, name + ".csv"), index_label="Date")
        row = {"algo": algo, "ticker": ticker, "seed": seed, "split": "val", "steps": steps,
               "trade_penalty": penalty, "window": WINDOW, **metrics}
        pd.DataFrame([row]).to_csv(results_path, mode="a", header=not os.path.exists(results_path), index=False)

        print(f"[{name}] done in {time.time() - start:.0f}s: validation return {metrics['cumulative_return']:+.1%}, "
              f"Sharpe {metrics['sharpe']:.2f}, trades {metrics['num_trades']:.0f}", flush=True)


if __name__ == "__main__":
    main()
