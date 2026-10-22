"""Sanity checks that protect the project from the classic mistakes.

Run from the repo root:  python -m pytest tests -q     (or: python tests/test_sanity.py)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.baselines import backtest, buy_and_hold_signal, sma_crossover_signal
from src.data import clean, make_synthetic, split_by_date
from src.features import FEATURE_COLUMNS, Normalizer, build_features
from src.metrics import compute_metrics


def _df():
    return clean(make_synthetic("TEST"))[0]


def test_splits_do_not_overlap_and_are_ordered():
    parts = split_by_date(_df())
    assert parts["train"].index.max() < parts["val"].index.min()
    assert parts["val"].index.max() < parts["test"].index.min()


def test_buy_and_hold_matches_price_return_minus_one_entry_cost():
    df = _df()
    close = df["Close"]
    net, pos = backtest(buy_and_hold_signal(close), close, cost=config.COST)
    got = (1 + net).prod() - 1
    # We buy at close[0]. Day 1 earns (close[1]/close[0] - 1) minus the entry cost (subtracted, not multiplied).
    # After that we just hold, so the price ratio carries on.
    expected = (close.iloc[1] / close.iloc[0] - config.COST) * (close.iloc[-1] / close.iloc[1]) - 1
    assert abs(got - expected) < 1e-9, (got, expected)


def test_always_flat_returns_zero():
    df = _df()
    net, _ = backtest(pd.Series(0.0, index=df.index), df["Close"])
    assert float(net.abs().sum()) == 0.0


def test_no_lookahead_in_backtest():
    """Changing tomorrow's price must not change today's position or today's return."""
    df = _df()
    close = df["Close"].copy()
    sig = sma_crossover_signal(close)
    net1, _ = backtest(sig, close)
    close2 = close.copy()
    close2.iloc[-1] *= 2.0
    net2, _ = backtest(sma_crossover_signal(close2), close2)
    assert net1.iloc[:-2].equals(net2.iloc[:-2])


def test_normalizer_uses_train_statistics_only():
    df = _df()
    feats = build_features(df)
    parts = split_by_date(feats)
    norm = Normalizer().fit(parts["train"])
    assert np.allclose(norm.mean_.values, parts["train"].mean().values)
    # Val/test must NOT be re-centered on themselves
    val_z = norm.transform(parts["val"])
    assert not np.allclose(val_z.mean().values, 0.0, atol=1e-6)


def test_features_have_expected_columns_and_no_nans():
    feats = build_features(_df())
    assert list(feats.columns) == FEATURE_COLUMNS
    assert not feats.isna().any().any()


def test_metrics_on_known_series():
    r = pd.Series([0.01, -0.01, 0.01, -0.01])
    m = compute_metrics(r)
    assert abs(m["cumulative_return"] - ((1.01 * 0.99) ** 2 - 1)) < 1e-12
    assert m["max_drawdown"] <= 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
