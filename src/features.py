"""Feature engineering + train-only normalization.

Every feature at row t uses information available at the close of day t only.
Normalization statistics are fit on the TRAIN split and reused unchanged for val/test.
"""
import json

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1", "ret_5", "ret_20",
    "sma10_ratio", "sma50_ratio",
    "ema_ratio", "macd", "macd_hist",
    "rsi14", "vol20",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.fillna(100.0).where(down.notna(), np.nan) / 100.0  # scaled to [0, 1]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    logret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    f["ret_1"] = logret
    f["ret_5"] = np.log(c / c.shift(5))
    f["ret_20"] = np.log(c / c.shift(20))
    f["sma10_ratio"] = c / c.rolling(10).mean() - 1
    f["sma50_ratio"] = c / c.rolling(50).mean() - 1
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    f["ema_ratio"] = ema12 / ema26 - 1
    macd = (ema12 - ema26) / c
    f["macd"] = macd
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    f["rsi14"] = _rsi(c)
    f["vol20"] = logret.rolling(20).std() * np.sqrt(252)
    return f.dropna()


class Normalizer:
    """z-score using statistics from the training split only; clips to +/- clip."""

    def __init__(self, clip: float = 5.0):
        self.clip = clip
        self.mean_ = None
        self.std_ = None

    def fit(self, train_features: pd.DataFrame) -> "Normalizer":
        self.mean_ = train_features.mean()
        self.std_ = train_features.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, feats: pd.DataFrame) -> pd.DataFrame:
        assert self.mean_ is not None, "call fit() on the training split first"
        return ((feats - self.mean_) / self.std_).clip(-self.clip, self.clip)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump({"mean": self.mean_.to_dict(), "std": self.std_.to_dict(), "clip": self.clip}, fh, indent=2)
