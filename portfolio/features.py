"""Cross-sectional feature panel for the return forecaster.

Every feature at date d uses data up to and including d only. Features are rank-normalised
across stocks on each date (so the model learns relative, not absolute, relationships), and the
target is the cross-sectional rank of the forward `horizon`-day return.

Note: fundamentals (P/E, ROE, ...) are deliberately excluded. yfinance only serves the *current*
snapshot, so using it for historical training rows would leak look-ahead information.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .risk import TRADING_DAYS, pct

FEATURES = ["mom_1m", "mom_3m", "mom_6m", "mom_12_1", "vol_1m", "vol_3m",
            "drawdown_12m", "rsi_14", "volume_trend", "beta_6m"]
MIN_HISTORY = 252


@dataclass
class FeaturePanel:
    X: np.ndarray          # (rows, n_features) rank-normalised features
    y: np.ndarray          # cross-sectional rank of forward return (NaN if not yet realised)
    fwd: np.ndarray        # forward return minus cross-sectional mean (NaN if not realised)
    pos: np.ndarray        # integer position of the row's date in `calendar`
    ticker: np.ndarray
    calendar: pd.DatetimeIndex
    horizon: int
    feature_names: list

    def rows_at(self, p: int) -> np.ndarray:
        return np.flatnonzero(self.pos == p)


def _cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True) - 0.5


def _long(df: pd.DataFrame) -> pd.Series:
    d = df.copy()
    d.index.name, d.columns.name = "date", "ticker"
    return d.unstack()  # index (ticker, date)


def compute_features(close: pd.DataFrame, volume: pd.DataFrame | None,
                     bench: pd.Series | None) -> dict[str, pd.DataFrame]:
    ret = pct(close)
    f = {
        "mom_1m": pct(close, 21),
        "mom_3m": pct(close, 63),
        "mom_6m": pct(close, 126),
        "mom_12_1": close.shift(21) / close.shift(MIN_HISTORY) - 1.0,   # skip the most recent month
        "vol_1m": ret.rolling(21).std() * np.sqrt(TRADING_DAYS),
        "vol_3m": ret.rolling(63).std() * np.sqrt(TRADING_DAYS),
        "drawdown_12m": close / close.rolling(MIN_HISTORY, min_periods=126).max() - 1.0,
    }
    delta = close.diff()
    up, dn = delta.clip(lower=0), (-delta).clip(lower=0)
    rs = up.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / \
        dn.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["rsi_14"] = 100 - 100 / (1 + rs)
    if volume is not None and volume.notna().any().any():
        f["volume_trend"] = np.log((volume.rolling(21).mean() + 1) / (volume.rolling(126).mean() + 1))
    else:
        f["volume_trend"] = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    if bench is not None and len(bench):
        b = pct(bench.reindex(close.index).ffill())
        m = 126                                                 # rolling OLS beta via moments
        eb, ebb = b.rolling(m).mean(), (b * b).rolling(m).mean()
        cov_rb = ret.mul(b, axis=0).rolling(m).mean() - ret.rolling(m).mean().mul(eb, axis=0)
        f["beta_6m"] = cov_rb.div(ebb - eb ** 2, axis=0)
    else:
        f["beta_6m"] = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def build_feature_panel(close: pd.DataFrame, volume: pd.DataFrame | None = None,
                        bench: pd.Series | None = None, horizon: int = 21) -> FeaturePanel:
    close = close.sort_index().astype(float)
    if volume is not None:
        volume = volume.reindex(index=close.index, columns=close.columns).astype(float)
    feats = compute_features(close, volume, bench)
    ranked = {k: _cs_rank(v) for k, v in feats.items()}

    fwd = close.shift(-horizon) / close - 1.0
    cols = {k: _long(v) for k, v in ranked.items()}
    cols["y"] = _long(_cs_rank(fwd))
    cols["fwd"] = _long(fwd.sub(fwd.mean(axis=1), axis=0))
    cols["_px"] = _long(close.notna().astype(float))
    base = cols["mom_1m"].index                                  # all frames share one (ticker, date) layout
    panel = pd.DataFrame({k: v.values for k, v in cols.items()}, index=base)
    panel = panel.swaplevel().sort_index()                       # (date, ticker)

    keep = (panel["_px"] > 0) & panel["mom_12_1"].notna()
    panel = panel[keep].copy()
    panel[FEATURES] = panel[FEATURES].fillna(0.0)
    dates = panel.index.get_level_values("date")
    return FeaturePanel(
        X=panel[FEATURES].values.astype(np.float32),
        y=panel["y"].values.astype(float),
        fwd=panel["fwd"].values.astype(float),
        pos=close.index.get_indexer(dates),
        ticker=panel.index.get_level_values("ticker").values,
        calendar=close.index, horizon=horizon, feature_names=list(FEATURES))
