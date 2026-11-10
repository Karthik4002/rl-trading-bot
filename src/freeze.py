"""Freeze the final settings. Run ONCE:  python -m src.freeze ppo 100000 0.001"""
import datetime
import json
import os
import sys

from . import config

PATH = "config_frozen.json"

if os.path.exists(PATH):
    sys.exit("config_frozen.json already exists. The config is frozen. Do not change it.")

algo, steps, penalty = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
frozen = {
    "algo": algo, "ticker": "SPY", "steps": steps, "trade_penalty": penalty,
    "window": 5, "seeds": config.RL_SEEDS, "cost": config.COST,
    "frozen_on": str(datetime.date.today()),
}
with open(PATH, "w") as f:
    json.dump(frozen, f, indent=2)
print("Frozen:", frozen)