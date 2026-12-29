"""Covariance estimators and portfolio statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from sklearn.covariance import LedoitWolf
    HAS_LW = True
except ImportError:  # pragma: no cover
    HAS_LW = False

TRADING_DAYS = 252
COV_METHODS = ["Ledoit-Wolf", "Sample", "EWMA (63d half-life)"]


def pct(df, periods: int = 1):
    """k-period simple return. Version-agnostic (no pct_change fill_method quirks)."""
    return df / df.shift(periods) - 1.0


def _ewma_cov(R: np.ndarray, halflife: float = 63, diag_shrink: float = 0.1) -> np.ndarray:
    T = len(R)
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(T - 1, -1, -1)
    w = w / w.sum()
    X = R - (w[:, None] * R).sum(axis=0)
    cov = (X * w[:, None]).T @ X
    # Effective sample is small relative to n assets: shrink slightly toward the diagonal.
    return (1 - diag_shrink) * cov + diag_shrink * np.diag(np.diag(cov))


def estimate_inputs(returns: pd.DataFrame, cov_method: str = "Ledoit-Wolf"):
    """Annualised (historical mean, covariance) from daily simple returns."""
    R = returns.values
    mu = returns.mean().values * TRADING_DAYS
    if cov_method == "Ledoit-Wolf" and HAS_LW:
        cov = LedoitWolf().fit(R).covariance_ * TRADING_DAYS
    elif cov_method.startswith("EWMA"):
        cov = _ewma_cov(R) * TRADING_DAYS
    else:
        cov = np.cov(R, rowvar=False) * TRADING_DAYS
    return mu, (cov + cov.T) / 2


def portfolio_stats(w, mu, cov, rf):
    r = float(w @ mu)
    v = float(np.sqrt(w @ cov @ w))
    return r, v, (r - rf) / v


def max_drawdown(cum) -> float:
    cum = pd.Series(cum)
    return float((cum / cum.cummax() - 1).min())


def performance_metrics(wealth: pd.Series, rf: float) -> dict:
    """CAGR / vol / Sharpe / max drawdown from a daily wealth curve."""
    r = wealth.pct_change().dropna()
    years = max(len(r) / TRADING_DAYS, 1e-9)
    vol = float(r.std() * np.sqrt(TRADING_DAYS))
    cagr = float((wealth.iloc[-1] / wealth.iloc[0]) ** (1 / years) - 1)
    sharpe = float((r.mean() * TRADING_DAYS - rf) / vol) if vol > 0 else float("nan")
    return {"CAGR (%)": cagr * 100, "Volatility (%)": vol * 100, "Sharpe": sharpe,
            "Max Drawdown (%)": max_drawdown(wealth) * 100}
