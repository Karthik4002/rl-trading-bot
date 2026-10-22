"""Performance metrics computed from daily NET simple returns (costs already deducted)."""
import numpy as np
import pandas as pd

from . import config


def equity_curve(net_returns: pd.Series) -> pd.Series:
    return (1.0 + net_returns).cumprod()


def compute_metrics(net_returns: pd.Series, position: pd.Series | None = None) -> dict:
    r = net_returns.dropna()
    n = len(r)
    eq = equity_curve(r)
    cum = float(eq.iloc[-1] - 1.0)
    ann = float(eq.iloc[-1] ** (config.TRADING_DAYS / n) - 1.0)
    std = r.std(ddof=1)
    excess = r - config.RISK_FREE / config.TRADING_DAYS
    sharpe = float(excess.mean() / std * np.sqrt(config.TRADING_DAYS)) if std > 0 else float("nan")
    mdd = float((eq / eq.cummax() - 1.0).min())
    out = {
        "cumulative_return": cum,
        "annualized_return": ann,
        "sharpe": sharpe,
        "max_drawdown": mdd,
    }
    if position is not None:
        changes = position.diff().abs()
        changes.iloc[0] = abs(position.iloc[0])
        out["annual_turnover"] = float(changes.sum() / n * config.TRADING_DAYS)
        out["num_trades"] = int((changes > 0).sum())
    return out
