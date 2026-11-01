"""Compare RL and the baselines on the VALIDATION years, on exactly the same days.

Run:  python -m src.compare SPY

Prints a table, saves results/val_comparison_<TICKER>.csv and a chart.
Works before any RL run too (it then shows only the baselines).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .evaluate import baseline_results

GROUP = ["algo", "steps", "trade_penalty"]


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    os.makedirs(config.RESULTS_ROOT, exist_ok=True)

    base_metrics, base_curves = baseline_results(ticker, "val")
    rows = []
    for name, m in base_metrics.items():
        rows.append({"strategy": name, "return": m["cumulative_return"], "return_std": None,
                     "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"], "trades": m["num_trades"]})

    path = os.path.join(config.RESULTS_ROOT, "rl_results.csv")
    groups = []
    if os.path.exists(path):
        rl = pd.read_csv(path)
        rl = rl[(rl["ticker"] == ticker) & (rl["split"] == "val")]
        rl = rl.drop_duplicates(subset=["algo", "ticker", "seed", "steps", "trade_penalty", "window"], keep="last")
        for (algo, steps, pen), g in rl.groupby(GROUP):
            rows.append({"strategy": f"{algo} steps={steps} penalty={pen:g} ({len(g)} seeds)",
                         "return": g["cumulative_return"].mean(), "return_std": g["cumulative_return"].std(),
                         "sharpe": g["sharpe"].mean(), "max_drawdown": g["max_drawdown"].mean(),
                         "trades": g["num_trades"].mean()})
            groups.append((algo, steps, pen, g))

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(config.RESULTS_ROOT, f"val_comparison_{ticker}.csv"), index=False)
    print(f"\nVALIDATION YEARS ({ticker}), same days for every strategy. RL rows are the mean over seeds.\n")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160, "display.max_colwidth", 60):
        print(table.to_string(index=False))

    # Chart: every RL seed (thin lines) against buy-and-hold and the moving average
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name in ("buy_and_hold", "sma_50_200"):
        ax.plot(base_curves[name].index, (1 + base_curves[name]).cumprod(), lw=2.2, label=name)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][2:]
    for i, (algo, steps, pen, g) in enumerate(groups):
        color = colors[i % len(colors)]
        for j, seed in enumerate(g["seed"]):
            file = os.path.join(config.CURVES_DIR, f"{algo}_{ticker}_st{int(steps)}_pen{float(pen):g}_seed{int(seed)}.csv")
            if not os.path.exists(file):
                continue
            net = pd.read_csv(file, index_col="Date", parse_dates=True)["net_return"]
            ax.plot(net.index, (1 + net).cumprod(), lw=0.9, alpha=0.7, color=color,
                    label=f"{algo} penalty={pen:g}" if j == 0 else None)
    ax.set_title(f"{ticker}: validation years, net of {config.COST:.1%} costs")
    ax.set_ylabel("Growth of $1")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(config.RESULTS_ROOT, f"rl_vs_baselines_val_{ticker}.png")
    fig.savefig(out, dpi=150)
    print(f"\nChart saved to {out}")


if __name__ == "__main__":
    main()
