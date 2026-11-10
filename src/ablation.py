"""Cost test on the VALIDATION years, using the frozen setting.

The same trained agents are judged with different trading costs (0%, 0.05%, 0.1%, 0.2%).
Nothing is retrained. Run:  python -m src.ablation
"""
import json
import os

import pandas as pd
from stable_baselines3 import A2C, PPO

from . import config
from .baselines import sma_crossover_signal
from .env import load_split
from .evaluate import load_full, run_policy
from .metrics import compute_metrics

ALGOS = {"ppo": PPO, "a2c": A2C}
COSTS = [0.0, 0.0005, 0.001, 0.002]

frozen = json.load(open("config_frozen.json"))
algo, steps, pen, ticker = frozen["algo"], frozen["steps"], frozen["trade_penalty"], frozen["ticker"]
val = load_split(ticker, "val")
sma = sma_crossover_signal(load_full(ticker)["Close"])

models = []
for seed in frozen["seeds"]:
    name = f"{algo}_{ticker}_st{steps}_pen{pen:g}_seed{seed}"
    models.append(ALGOS[algo].load(os.path.join(config.MODELS_ROOT, name), device="cpu"))

rows = []
for cost in COSTS:
    baselines = {"buy_and_hold": lambda obs, date: 1,
                 "sma_50_200": lambda obs, date: int(sma.loc[date])}
    for label, choose in baselines.items():
        net, pos = run_policy(val, choose, 5, cost)
        m = compute_metrics(net, pos)
        rows.append({"cost": f"{cost:.2%}", "strategy": label, "return": m["cumulative_return"],
                     "return_std": None, "sharpe": m["sharpe"], "trades": m["num_trades"]})
    per_seed = []
    for model in models:
        net, pos = run_policy(val, lambda obs, date: int(model.predict(obs, deterministic=True)[0]), 5, cost)
        per_seed.append(compute_metrics(net, pos))
    per_seed = pd.DataFrame(per_seed)
    rows.append({"cost": f"{cost:.2%}", "strategy": f"{algo} ({len(models)} seeds, mean)",
                 "return": per_seed["cumulative_return"].mean(), "return_std": per_seed["cumulative_return"].std(),
                 "sharpe": per_seed["sharpe"].mean(), "trades": per_seed["num_trades"].mean()})

table = pd.DataFrame(rows)
os.makedirs(config.RESULTS_ROOT, exist_ok=True)
out = os.path.join(config.RESULTS_ROOT, f"ablation_cost_{ticker}.csv")
table.to_csv(out, index=False)
with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
    print(table.to_string(index=False))
print(f"\nSaved {out}")