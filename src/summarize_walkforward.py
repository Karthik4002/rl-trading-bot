import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WF_DIR = os.path.join(ROOT, "results", "walkforward")
DATA_DIR = os.path.join(ROOT, "data")
TRADE_COST = 0.001


def load_prices(ticker):
    files = [f for f in glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)
             if ticker.upper() in os.path.basename(f).upper()]
    for path in sorted(files, key=len):
        df = pd.read_csv(path)
        if df.columns[0] in ("Price", "Ticker") or str(df.iloc[0, 0]) in ("Ticker", "Date"):
            df = pd.read_csv(path, skiprows=[1, 2]).rename(columns={"Price": "Date"})
        date_col = next((c for c in df.columns if c.lower() in ("date", "datetime")), None)
        if date_col is None and "Unnamed: 0" in df.columns:
            date_col = "Unnamed: 0"
        price_col = next((c for c in ("Adj Close", "adj_close", "Close", "close") if c in df.columns), None)
        if date_col and price_col:
            s = pd.Series(pd.to_numeric(df[price_col], errors="coerce").values,
                          index=pd.DatetimeIndex(pd.to_datetime(df[date_col], errors="coerce", utc=True)).tz_localize(None))
            s = s.dropna().sort_index()
            print(f"{ticker}: prices from {os.path.relpath(path, ROOT)} ({price_col})")
            return s
    sys.exit(f"No price file with a date and close column found for {ticker} in {DATA_DIR}")


def buy_and_hold(prices, year):
    p = prices[prices.index.year == year]
    daily = p.pct_change().dropna()
    equity = (p / p.iloc[0]) * (1 - TRADE_COST)
    total = equity.iloc[-1] - 1
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0
    mdd = (equity / equity.cummax() - 1).min()
    return total, sharpe, mdd


def main():
    runs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(WF_DIR, "runs_*.csv")))],
                     ignore_index=True)
    test = runs[runs["split"] == "test"]

    prices = {t: load_prices(t) for t in sorted(test["ticker"].unique())}

    by_fold = (test.groupby(["algo", "ticker", "fold", "year"])
               .agg(seeds=("seed", "nunique"),
                    mean_return=("cumulative_return", "mean"),
                    std_return=("cumulative_return", "std"),
                    mean_sharpe=("sharpe", "mean"),
                    mean_max_drawdown=("max_drawdown", "mean"),
                    mean_trades=("num_trades", "mean"))
               .reset_index())

    bh = by_fold.apply(lambda r: buy_and_hold(prices[r["ticker"]], int(r["year"])), axis=1, result_type="expand")
    by_fold[["bh_return", "bh_sharpe", "bh_max_drawdown"]] = bh
    by_fold["return_minus_bh"] = by_fold["mean_return"] - by_fold["bh_return"]
    by_fold["beats_bh"] = by_fold["return_minus_bh"] > 0

    seeds_beating = (test.merge(by_fold[["algo", "ticker", "fold", "bh_return"]], on=["algo", "ticker", "fold"])
                     .assign(win=lambda d: d["cumulative_return"] > d["bh_return"])
                     .groupby(["algo", "ticker", "fold"])["win"].sum().rename("seeds_beating_bh"))
    by_fold = by_fold.merge(seeds_beating, on=["algo", "ticker", "fold"])

    rows = []
    for (algo, ticker), g in by_fold.groupby(["algo", "ticker"]):
        diff = g["return_minus_bh"].values
        t_p = stats.ttest_rel(g["mean_return"], g["bh_return"]).pvalue if len(g) > 1 else np.nan
        w_p = stats.wilcoxon(diff).pvalue if len(g) > 1 and np.any(diff != 0) else np.nan
        rows.append({
            "algo": algo, "ticker": ticker, "folds": len(g),
            "folds_beating_bh": int(g["beats_bh"].sum()),
            "mean_return": g["mean_return"].mean(), "mean_bh_return": g["bh_return"].mean(),
            "mean_difference": diff.mean(),
            "mean_sharpe": g["mean_sharpe"].mean(), "mean_bh_sharpe": g["bh_sharpe"].mean(),
            "mean_max_drawdown": g["mean_max_drawdown"].mean(), "mean_bh_max_drawdown": g["bh_max_drawdown"].mean(),
            "paired_t_p": t_p, "wilcoxon_p": w_p,
        })
    overall = pd.DataFrame(rows)

    by_fold.to_csv(os.path.join(WF_DIR, "summary_by_fold.csv"), index=False)
    overall.to_csv(os.path.join(WF_DIR, "summary_overall.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pct = lambda x: f"{x * 100:+.1f}%"
    show = by_fold[["algo", "ticker", "year", "mean_return", "std_return", "bh_return",
                    "mean_sharpe", "bh_sharpe", "seeds_beating_bh"]].copy()
    for c in ("mean_return", "std_return", "bh_return"):
        show[c] = show[c].map(pct)
    show[["mean_sharpe", "bh_sharpe"]] = show[["mean_sharpe", "bh_sharpe"]].round(2)
    print("\nTest year results (mean of 5 seeds vs buy-and-hold)")
    print(show.to_string(index=False))

    out = overall[["algo", "ticker", "folds_beating_bh", "folds", "mean_return", "mean_bh_return",
                   "mean_sharpe", "mean_bh_sharpe", "paired_t_p", "wilcoxon_p"]].copy()
    for c in ("mean_return", "mean_bh_return"):
        out[c] = out[c].map(pct)
    out = out.round({"mean_sharpe": 2, "mean_bh_sharpe": 2, "paired_t_p": 3, "wilcoxon_p": 3})
    print("\nSummary across folds")
    print(out.to_string(index=False))
    print(f"\nSaved summary_by_fold.csv and summary_overall.csv in {os.path.relpath(WF_DIR, ROOT)}")


if __name__ == "__main__":
    main()
