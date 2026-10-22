"""Download, clean and split daily OHLCV data.

Usage (from the repo root):
    python -m src.data                 # download real data from Yahoo Finance
    python -m src.data --synthetic     # generate fake GBM data (for testing the pipeline only)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import config

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(
        ticker, start=config.START, end=config.END,
        auto_adjust=True, progress=False,
    )
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    return df


def make_synthetic(ticker: str, seed: int = 0) -> pd.DataFrame:
    """Geometric Brownian motion on business days. For pipeline testing ONLY."""
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32) + seed)
    idx = pd.bdate_range(config.START, "2025-12-31")
    r = rng.normal(0.0004, 0.012, len(idx))
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * (1 + rng.normal(0, 0.002, len(idx)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, len(idx))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, len(idx))))
    vol = rng.integers(1_000_000, 50_000_000, len(idx))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx
    )


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize columns/index, drop bad rows, and return a data-quality report."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"

    report = {"rows_raw": int(len(df))}
    report["duplicate_dates"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="first")].sort_index()

    report["nan_cells"] = int(df.isna().sum().sum())
    report["rows_with_nan_ohlc"] = int(df[["Open", "High", "Low", "Close"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    report["nonpositive_prices"] = int((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum())
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]

    report["zero_volume_days"] = int((df["Volume"] == 0).sum())

    gaps = df.index.to_series().diff().dt.days
    report["gaps_over_4_calendar_days"] = [
        {"before": str(d.date()), "gap_days": int(g)} for d, g in gaps[gaps > 4].items()
    ]

    daily = df["Close"].pct_change()
    report["moves_over_20pct"] = [
        {"date": str(d.date()), "return": round(float(v), 4)} for d, v in daily[daily.abs() > 0.2].items()
    ]
    report["rows_clean"] = int(len(df))
    report["first_date"] = str(df.index[0].date())
    report["last_date"] = str(df.index[-1].date())
    return df, report


def split_by_date(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological split from config.SPLITS. Asserts the pieces never overlap."""
    parts = {name: df.loc[lo:hi] for name, (lo, hi) in config.SPLITS.items()}
    names = list(parts)
    for a, b in zip(names, names[1:]):
        assert parts[a].index.max() < parts[b].index.min(), f"{a} overlaps {b}"
    assert sum(len(p) for p in parts.values()) <= len(df)
    return parts


def load_processed(ticker: str) -> pd.DataFrame:
    path = os.path.join(config.PROCESSED_DIR, f"{ticker}.csv")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use fake data (testing only)")
    args = ap.parse_args()

    for d in (config.RAW_DIR, config.PROCESSED_DIR, config.RESULTS_ROOT):
        os.makedirs(d, exist_ok=True)

    all_reports = {}
    for t in config.TICKERS:
        raw = make_synthetic(t) if args.synthetic else download(t)
        raw.to_csv(os.path.join(config.RAW_DIR, f"{t}.csv"))
        df, rep = clean(raw)
        df.to_csv(os.path.join(config.PROCESSED_DIR, f"{t}.csv"))
        parts = split_by_date(df)
        rep["split_rows"] = {k: int(len(v)) for k, v in parts.items()}
        rep["synthetic"] = bool(args.synthetic)
        all_reports[t] = rep
        print(f"{t}: {rep['rows_clean']} rows, {rep['first_date']} -> {rep['last_date']}, "
              f"splits {rep['split_rows']}, nan_rows={rep['rows_with_nan_ohlc']}, "
              f"zero_vol={rep['zero_volume_days']}, gaps={len(rep['gaps_over_4_calendar_days'])}, "
              f"big_moves={len(rep['moves_over_20pct'])}")

    with open(os.path.join(config.RESULTS_ROOT, "data_report.json"), "w") as f:
        json.dump(all_reports, f, indent=2)


if __name__ == "__main__":
    main()
