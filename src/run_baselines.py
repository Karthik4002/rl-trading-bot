"""Run all baselines on every ticker and split; write tables and an equity-curve plot.

    python -m src.run_baselines
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .baselines import backtest, buy_and_hold_signal, random_signal, sma_crossover_signal
from .data import load_processed
from .metrics import compute_metrics, equity_curve


def run_ticker(ticker: str):
    df = load_processed(ticker)
    close = df["Close"]
    rows, curves = [], {}

    strategies = {
        "buy_and_hold": buy_and_hold_signal(close),
        f"sma_{config.SMA_FAST}_{config.SMA_SLOW}": sma_crossover_signal(close),
    }
    # Backtest on the FULL series so the 200-day SMA has history, then slice by split.
    # Nothing here is tuned, so looking at all splits does not leak anything.
    for name, sig in strategies.items():
        net, pos = backtest(sig, close)
        for split, (lo, hi) in config.SPLITS.items():
            n, p = net.loc[lo:hi], pos.loc[lo:hi]
            rows.append({"ticker": ticker, "strategy": name, "split": split, **compute_metrics(n, p)})
            if split == "test":
                curves[name] = equity_curve(n)

    # Random-action agent: average over many seeds
    for split, (lo, hi) in config.SPLITS.items():
        per_seed = []
        for s in range(config.RANDOM_SEEDS):
            net, pos = backtest(random_signal(close, s), close)
            per_seed.append(compute_metrics(net.loc[lo:hi], pos.loc[lo:hi]))
            if split == "test" and s == 0:
                curves["random (seed 0)"] = equity_curve(net.loc[lo:hi])
        agg = pd.DataFrame(per_seed).mean().to_dict()
        rows.append({"ticker": ticker, "strategy": f"random_mean_{config.RANDOM_SEEDS}_seeds", "split": split, **agg})
    return rows, curves


def main():
    os.makedirs(config.RESULTS_ROOT, exist_ok=True)
    all_rows = []
    fig, axes = plt.subplots(1, len(config.TICKERS), figsize=(6.5 * len(config.TICKERS), 4.2), squeeze=False)
    for ax, ticker in zip(axes[0], config.TICKERS):
        rows, curves = run_ticker(ticker)
        all_rows += rows
        for name, eq in curves.items():
            ax.plot(eq.index, eq.values, label=name, lw=1.4)
        ax.set_title(f"{ticker}: baseline equity curves, test period (net of {config.COST:.1%} costs)")
        ax.set_ylabel("Growth of $1")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_ROOT, "baseline_equity_test.png"), dpi=150)

    table = pd.DataFrame(all_rows)
    table.to_csv(os.path.join(config.RESULTS_ROOT, "baseline_results.csv"), index=False)
    show = table[table["split"] == "test"].drop(columns="split")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print("\nTEST-PERIOD BASELINES\n", show.to_string(index=False))
    print(f"\nSaved to {config.RESULTS_ROOT}/ (baseline_results.csv, baseline_equity_test.png)")


if __name__ == "__main__":
    main()
