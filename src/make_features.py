"""Build the input features for each stock and save them.

Run:  python -m src.make_features

Steps for each stock:
  1. Make the indicators (returns, moving averages, RSI, MACD, volatility)
  2. Split the dates into train / validation / test
  3. Learn the average and spread from the TRAIN years only
  4. Use those same numbers to scale all years (this avoids peeking at the future)
  5. Save the result to data/processed/<TICKER>_features.csv
"""
import os

from . import config
from .data import load_processed, split_by_date
from .features import Normalizer, build_features


def main():
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)

    for ticker in config.TICKERS:
        prices = load_processed(ticker)

        # Step 1: make the indicators
        feats = build_features(prices)

        # Step 2: split by date
        parts = split_by_date(feats)

        # Step 3: learn the scaling numbers from the TRAIN years only
        scaler = Normalizer().fit(parts["train"])

        # Step 4: scale every year with those same numbers
        scaled = scaler.transform(feats)

        # Keep the Close price next to the features (the RL environment needs it)
        out = scaled.join(prices["Close"])

        # Step 5: save
        out.to_csv(os.path.join(config.PROCESSED_DIR, f"{ticker}_features.csv"))
        scaler.save(os.path.join(config.PROCESSED_DIR, f"{ticker}_scaler.json"))

        # Quick check: train average should be near 0. Val/test should NOT be exactly 0.
        scaled_parts = split_by_date(scaled)
        print(f"\n{ticker}: {len(out)} rows, {len(feats.columns)} features")
        for name, part in scaled_parts.items():
            print(f"  {name:5s} rows={len(part):5d}  average of all feature means = {part.mean().mean():+.3f}")


if __name__ == "__main__":
    main()
