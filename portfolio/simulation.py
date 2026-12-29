"""Forward simulation of portfolio outcomes."""
from __future__ import annotations

import numpy as np

from .risk import TRADING_DAYS


def stationary_bootstrap(log_returns: np.ndarray, years: float, investment: float,
                         sims: int = 10_000, mean_block: int = 21,
                         drift: float | None = None, seed: int = 42) -> np.ndarray:
    """Terminal values from a stationary block bootstrap (Politis-Romano).

    Resampling contiguous blocks (mean length `mean_block` days) keeps volatility clustering and
    short-term autocorrelation that an i.i.d. bootstrap destroys, so tail risk is less understated.
    If `drift` (annual expected LOG return) is given, the sample is re-centred on it, which removes
    the in-sample optimism of the historical mean.
    """
    rng = np.random.default_rng(seed)
    r = np.asarray(log_returns, float)
    n, days = len(r), int(years * TRADING_DAYS)
    centre = r.mean() if drift is None else drift / TRADING_DAYS
    r = r - r.mean() + centre
    p = 1.0 / max(mean_block, 1)
    idx = rng.integers(0, n, size=sims)
    total = r[idx].copy()
    for _ in range(days - 1):
        jump = rng.random(sims) < p
        idx = np.where(jump, rng.integers(0, n, size=sims), (idx + 1) % n)
        total += r[idx]
    return investment * np.exp(total)
