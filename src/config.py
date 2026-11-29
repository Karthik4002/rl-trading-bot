"""Single source of truth for the project's scope. Change things here, not in the code."""
import os

# --- Scope ---
TICKERS = ["SPY", "AAPL"]
START = os.environ.get("RL_START", "2010-01-01")
END = "2026-01-01"  # yfinance end date is exclusive, so this covers all of 2025

# --- Chronological split (inclusive date ranges, no shuffling) ---
SPLITS = {
    "train": ("2010-01-01", "2020-12-31"),
    "val": ("2021-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2025-12-31"),
}

# --- Backtest / environment assumptions ---
COST = 0.001          # 0.1% of traded notional per position change
TRADING_DAYS = 252
RISK_FREE = 0.0       # Sharpe uses a zero risk-free rate (state this in the report)

# --- Baselines (fixed in advance, NOT tuned) ---
SMA_FAST = 50
SMA_SLOW = 200
RANDOM_SEEDS = 100    # random-action baseline is averaged over this many seeds

# --- RL experiments (used from Session 4 onward) ---
RL_SEEDS = [0, 1, 2, 3, 4]

# --- Paths (override with env vars, e.g. to test on synthetic data) ---
DATA_ROOT = os.environ.get("RL_DATA_ROOT", "data")
RESULTS_ROOT = os.environ.get("RL_RESULTS_ROOT", "results")
MODELS_ROOT = os.environ.get("RL_MODELS_ROOT", "models")
CURVES_DIR = os.path.join(RESULTS_ROOT, "curves")
RAW_DIR = os.path.join(DATA_ROOT, "raw")
PROCESSED_DIR = os.path.join(DATA_ROOT, "processed")
