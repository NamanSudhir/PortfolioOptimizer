"""Black-Litterman expected returns, with ML forecasts as the investor views.

Prior      : market-implied equilibrium returns  pi = delta * Sigma * w_mkt
Views      : absolute view on every asset, Q = pi + alpha, where the ML score is converted
             to alpha with Grinold's rule  alpha = IC * sigma * z * sqrt(periods/yr)
Confidence : the view uncertainty Omega shrinks as the (out-of-sample) IC grows, so a model
             with no demonstrated skill leaves the prior untouched.
Posterior  : mu = pi + tau*Sigma (tau*Sigma + Omega)^-1 (Q - pi)      (P = I)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .risk import TRADING_DAYS


def implied_risk_aversion(bench_returns: pd.Series, rf: float, default: float = 2.5,
                          lo: float = 1.5, hi: float = 6.0) -> float:
    """delta = (E[r_m] - rf) / var_m from the benchmark, clipped to a sane range."""
    r = pd.Series(bench_returns).dropna()
    if len(r) < 60:
        return default
    var = float(r.var() * TRADING_DAYS)
    excess = float(r.mean() * TRADING_DAYS - rf)
    if var <= 0 or excess <= 0:
        return default
    return float(np.clip(excess / var, lo, hi))


def market_weights(mcaps: pd.Series | None, names) -> np.ndarray:
    """Market-cap weights; falls back to equal weights if caps are mostly unavailable."""
    n = len(names)
    eq = np.full(n, 1.0 / n)
    if mcaps is None:
        return eq
    m = pd.Series(mcaps).reindex(list(names)).astype(float)
    m[m <= 0] = np.nan
    if m.notna().mean() < 0.7:
        return eq
    m = m.fillna(m.median())
    return (m / m.sum()).values


def bl_expected_returns(cov: np.ndarray, w_mkt: np.ndarray, delta: float, rf: float,
                        scores: np.ndarray | None = None, ic: float = 0.0,
                        tau: float = 0.05, conf_scale: float = 15.0,
                        horizon: int = 21) -> dict:
    """Return dict(mu, pi, alpha, confidence). mu and pi are TOTAL annual returns (include rf)."""
    n = len(w_mkt)
    pi = delta * cov @ w_mkt                      # excess returns
    if scores is None or ic <= 0 or not np.isfinite(ic):
        return dict(mu=pi + rf, pi=pi + rf, alpha=np.zeros(n), confidence=0.0)

    sigma = np.sqrt(np.diag(cov))
    z = np.clip(np.nan_to_num(scores), -2.5, 2.5)
    alpha = ic * sigma * z * np.sqrt(TRADING_DAYS / horizon)
    Q = pi + alpha
    conf = float(np.clip(ic * conf_scale, 0.05, 0.9))
    omega = tau * np.diag(cov) * (1.0 - conf) / conf
    tS = tau * cov
    post = pi + tS @ np.linalg.solve(tS + np.diag(omega), Q - pi)
    return dict(mu=post + rf, pi=pi + rf, alpha=alpha, confidence=conf)
