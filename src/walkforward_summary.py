"""Summarize the walk-forward results for one stock.

Run:  python -m src.walkforward_summary SPY

Saves to results/walkforward/:
  table_<TICKER>.csv     every fold's TEST year: each strategy's return, Sharpe, drawdown, trades
                         (RL rows are the mean over seeds, with the spread across seeds)
  summary_<TICKER>.csv   across folds: in how many folds RL beats each baseline, and a paired test
  chart_<TICKER>.png     test-year return per fold for each strategy
Works with only some folds finished: it uses the folds that are done.
"""
import glob
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .baselines import sma_crossover_signal
from .data import load_processed
from .evaluate import run_policy
from .metrics import compute_metrics
from .walkforward import FOLDS, WF_DIR, fold_data

METRICS = ["cumulative_return", "sharpe", "max_drawdown", "num_trades"]


def baseline_rows(ticker, fold):
    """Buy-and-hold, moving average, always flat and random trading on this fold's test year."""
    test = fold_data(ticker, fold)["test"]
    sma = sma_crossover_signal(load_processed(ticker)["Close"])
    rows = []
    for name, choose in {"buy_and_hold": lambda obs, date: 1,
                         "sma_50_200": lambda obs, date: int(sma.loc[date]),
                         "always_flat": lambda obs, date: 0}.items():
        net, pos = run_policy(test, choose)
        rows.append({"strategy": name, **compute_metrics(net, pos)})
    per_seed = []
    for s in range(config.RANDOM_SEEDS):
        rng = np.random.default_rng(s)
        net, pos = run_policy(test, lambda obs, date: int(rng.integers(0, 2)))
        per_seed.append(compute_metrics(net, pos))
    rows.append({"strategy": "random", **pd.DataFrame(per_seed).mean().to_dict()})
    return rows


def wilcoxon_exact(diffs):
    """Two-sided exact Wilcoxon signed-rank test for a small number of paired differences."""
    d = np.array([x for x in diffs if x != 0])
    n = len(d)
    if n == 0:
        return float("nan")
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    observed = ranks[d > 0].sum()
    center = ranks.sum() / 2
    extreme = 0
    for signs in itertools.product([0, 1], repeat=n):
        w = ranks[np.array(signs, dtype=bool)].sum()
        if abs(w - center) >= abs(observed - center) - 1e-12:
            extreme += 1
    return extreme / 2 ** n


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    files = glob.glob(os.path.join(WF_DIR, f"runs_*_{ticker}.csv"))
    if not files:
        sys.exit(f"No walk-forward runs for {ticker} yet.")
    runs = pd.concat([pd.read_csv(f) for f in files])
    runs = runs[runs["split"] == "test"].drop_duplicates(subset=["algo", "fold", "seed"], keep="last")

    table = []
    for fold in sorted(runs["fold"].unique()):
        year = FOLDS[fold]["test"]
        for row in baseline_rows(ticker, fold):
            table.append({"fold": fold, "test_year": year, "seeds": None, **row})
        for algo, g in runs[runs["fold"] == fold].groupby("algo"):
            row = {"fold": fold, "test_year": year, "strategy": algo, "seeds": len(g)}
            for m in METRICS:
                row[m] = g[m].mean()
            row["return_std"] = g["cumulative_return"].std()
            table.append(row)
    table = pd.DataFrame(table)[["fold", "test_year", "strategy", "seeds", "cumulative_return", "return_std",
                                 "sharpe", "max_drawdown", "num_trades"]]
    table.to_csv(os.path.join(WF_DIR, f"table_{ticker}.csv"), index=False)

    wide = table.pivot(index="fold", columns="strategy", values="cumulative_return")
    wide_sharpe = table.pivot(index="fold", columns="strategy", values="sharpe")
    summary = []
    for algo in sorted(runs["algo"].unique()):
        for base in ("buy_and_hold", "sma_50_200"):
            both = wide[[algo, base]].dropna()
            diff = both[algo] - both[base]
            sh = wide_sharpe[[algo, base]].dropna()
            summary.append({"rl": algo, "baseline": base, "folds": len(both),
                            "rl_wins_return": int((diff > 0).sum()),
                            "mean_return_difference": diff.mean(),
                            "wilcoxon_p_return": wilcoxon_exact(diff.tolist()),
                            "rl_wins_sharpe": int((sh[algo] > sh[base]).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(WF_DIR, f"summary_{ticker}.csv"), index=False)

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print(f"\nWALK-FORWARD TEST YEARS ({ticker}). RL rows are the mean over seeds.\n")
        print(table.to_string(index=False))
        print(f"\nACROSS FOLDS ({ticker}):\n")
        print(summary.to_string(index=False))

    strategies = [s for s in ["buy_and_hold", "sma_50_200", "ppo", "a2c"] if s in wide.columns]
    years = [FOLDS[f]["test"] for f in wide.index]
    x = np.arange(len(years))
    width = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, s in enumerate(strategies):
        err = None
        if s in ("ppo", "a2c"):
            err = table[table["strategy"] == s].set_index("fold")["return_std"].reindex(wide.index).to_numpy()
        ax.bar(x + i * width - 0.4 + width / 2, wide[s].to_numpy(), width, yerr=err, capsize=3, label=s)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Return in the test year")
    ax.set_title(f"{ticker}: walk-forward test years, net of {config.COST:.1%} costs (RL = mean of seeds, bars = spread)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(WF_DIR, f"chart_{ticker}.png")
    fig.savefig(out, dpi=150)
    print(f"\nSaved table, summary and chart to {WF_DIR}")


if __name__ == "__main__":
    main()
