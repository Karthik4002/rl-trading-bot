"""Walk-forward evaluation with the frozen settings (no tuning here).

Fold k (k = 1..8): train 2010..(2015+k), validate (2016+k), test (2017+k).
For each fold, the feature scaling is learned again from that fold's training years only.

Run:  python -m src.walkforward ppo SPY          all 8 folds, 5 seeds
      python -m src.walkforward a2c AAPL 1,2     only folds 1 and 2

Each finished run is saved at once to results/walkforward/runs_<algo>_<ticker>.csv.
Runs already in that file are skipped, so it is safe to stop and start again.
"""
import json
import os
import sys
import time

import pandas as pd
import torch
from stable_baselines3 import A2C, PPO

from . import config
from .data import load_processed
from .env import TradingEnv
from .evaluate import run_policy
from .features import Normalizer, build_features
from .metrics import compute_metrics

ALGOS = {"ppo": PPO, "a2c": A2C}
FOLDS = {k: {"train_end": 2015 + k, "val": 2016 + k, "test": 2017 + k} for k in range(1, 9)}
WF_DIR = os.path.join(config.RESULTS_ROOT, "walkforward")
MODELS_DIR = os.path.join(config.MODELS_ROOT, "walkforward")


def fold_data(ticker, fold):
    """Features scaled with this fold's training years only. Returns train, val and test parts."""
    years = FOLDS[fold]
    prices = load_processed(ticker)
    feats = build_features(prices)
    train_end = f"{years['train_end']}-12-31"
    scaled = Normalizer().fit(feats.loc[:train_end]).transform(feats).join(prices["Close"])
    return {
        "train": scaled.loc[:train_end],
        "val": scaled.loc[f"{years['val']}-01-01":f"{years['val']}-12-31"],
        "test": scaled.loc[f"{years['test']}-01-01":f"{years['test']}-12-31"],
    }


def runs_file(algo, ticker):
    return os.path.join(WF_DIR, f"runs_{algo}_{ticker}.csv")


def already_done(path):
    if not os.path.exists(path):
        return set()
    runs = pd.read_csv(path)
    return set(zip(runs["algo"], runs["ticker"], runs["fold"], runs["seed"]))


def main():
    torch.set_num_threads(1)  # lets several terminals run side by side without slowing each other down
    algo = sys.argv[1].lower()
    ticker = sys.argv[2]
    folds = [int(f) for f in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(FOLDS)

    frozen = json.load(open("config_frozen.json"))
    steps = int(os.environ.get("RL_WF_STEPS", frozen["steps"]))
    penalty, window, seeds = frozen["trade_penalty"], frozen["window"], frozen["seeds"]

    os.makedirs(WF_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = runs_file(algo, ticker)
    done = already_done(path)

    for fold in folds:
        parts = fold_data(ticker, fold)
        years = FOLDS[fold]
        for seed in seeds:
            if (algo, ticker, fold, seed) in done:
                print(f"[{algo} {ticker} fold{fold} seed{seed}] already done, skipping", flush=True)
                continue
            start = time.time()
            env = TradingEnv(parts["train"], window=window, trade_penalty=penalty)
            model = ALGOS[algo]("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
            model.learn(total_timesteps=steps)
            model.save(os.path.join(MODELS_DIR, f"{algo}_{ticker}_fold{fold}_seed{seed}"))

            rows = []
            for split in ("val", "test"):
                net, pos = run_policy(parts[split], lambda obs, date: int(model.predict(obs, deterministic=True)[0]), window)
                rows.append({"algo": algo, "ticker": ticker, "fold": fold, "seed": seed, "split": split,
                             "year": years[split], "train_end": years["train_end"], "steps": steps,
                             "trade_penalty": penalty, **compute_metrics(net, pos)})
            pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

            test = rows[1]
            print(f"[{algo} {ticker} fold{fold} seed{seed}] done in {time.time() - start:.0f}s: "
                  f"test {years['test']} return {test['cumulative_return']:+.1%}, "
                  f"Sharpe {test['sharpe']:.2f}, trades {test['num_trades']}", flush=True)


if __name__ == "__main__":
    main()
