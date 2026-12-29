"""XGBoost cross-sectional return forecaster with purged walk-forward validation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from xgboost import XGBRegressor

from .features import FeaturePanel

DEFAULT_PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=50, reg_lambda=10.0,
                      tree_method="hist", random_state=0, n_jobs=4, verbosity=0)


def _train_idx(panel: FeaturePanel, anchor: int, step: int) -> np.ndarray:
    """Rows whose forward-return window has fully ended by `anchor` (purged: no label overlap)."""
    m = (panel.pos + panel.horizon <= anchor) & np.isfinite(panel.y) & (panel.pos % step == 0)
    return np.flatnonzero(m)


def fit_model(panel: FeaturePanel, anchor: int, step: int = 5, min_dates: int = 80,
              params: dict | None = None):
    idx = _train_idx(panel, anchor, step)
    if len(np.unique(panel.pos[idx])) < min_dates:
        return None
    model = XGBRegressor(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(panel.X[idx], panel.y[idx])
    return model


def score_assets(model, panel: FeaturePanel, p: int, tickers) -> pd.Series:
    """Cross-sectional z-score of model predictions at position p (0 for assets without a row)."""
    rows = panel.rows_at(p)
    if len(rows) < 8:
        return pd.Series(0.0, index=list(tickers))
    pred = model.predict(panel.X[rows])
    z = (pred - pred.mean()) / (pred.std() + 1e-12)
    return pd.Series(z, index=panel.ticker[rows]).reindex(list(tickers)).fillna(0.0)


def rank_ic(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    ra, rb = rankdata(a[m]), rankdata(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclass
class WalkForwardResult:
    ic: pd.DataFrame            # index=date, columns: ic, spread
    importance: pd.Series | None


def walk_forward_ic(panel: FeaturePanel, step: int = 5, refit_every: int = 63,
                    min_dates: int = 80, params: dict | None = None,
                    max_anchors: int | None = None) -> WalkForwardResult:
    """Refit on purged expanding windows and score each later block out-of-sample.

    Per test date: rank IC between predictions and realised cross-sectional return rank, and the
    top-quintile minus bottom-quintile realised return spread.
    """
    labelled = np.isfinite(panel.y) & (panel.pos % step == 0)
    sample_pos = np.unique(panel.pos[labelled])
    if len(sample_pos) <= min_dates:
        return WalkForwardResult(pd.DataFrame(columns=["ic", "spread"]), None)
    first_anchor = int(sample_pos[min_dates - 1]) + panel.horizon
    anchors = list(range(first_anchor, int(sample_pos[-1]), refit_every))
    if max_anchors:
        anchors = anchors[-max_anchors:]

    rows, importance = [], None
    for a in anchors:
        model = fit_model(panel, a, step, min_dates, params)
        if model is None:
            continue
        importance = pd.Series(model.feature_importances_, index=panel.feature_names)
        for p in sample_pos[(sample_pos > a) & (sample_pos <= a + refit_every)]:
            r = panel.rows_at(int(p))
            if len(r) < 8:
                continue
            pred = model.predict(panel.X[r])
            ic = rank_ic(pred, panel.y[r])
            q = max(len(r) // 5, 1)
            order = np.argsort(pred)
            spread = np.nanmean(panel.fwd[r][order[-q:]]) - np.nanmean(panel.fwd[r][order[:q]])
            rows.append((panel.calendar[int(p)], ic, spread))
    df = pd.DataFrame(rows, columns=["date", "ic", "spread"]).set_index("date")
    return WalkForwardResult(df, importance)


def summarize_ic(ic_df: pd.DataFrame, horizon: int, step: int) -> dict:
    ic = ic_df["ic"].dropna()
    if len(ic) < 3:
        return {}
    sub = ic.iloc[::max(1, int(np.ceil(horizon / step)))]          # non-overlapping observations
    t = float(sub.mean() / (sub.std(ddof=1) / np.sqrt(len(sub)))) if len(sub) > 2 and sub.std() > 0 else float("nan")
    return {"mean_ic": float(ic.mean()), "icir": float(ic.mean() / ic.std()) if ic.std() > 0 else float("nan"),
            "t_stat": t, "hit_rate": float((ic > 0).mean()), "spread": float(ic_df["spread"].mean()),
            "n": int(len(ic)), "n_independent": int(len(sub))}


def ic_estimate(realised, n_last: int = 12, k0: int = 6, ic0: float = 0.02) -> float:
    """Bayesian-shrunk mean of recent out-of-sample ICs toward a conservative prior ic0."""
    r = np.asarray(list(realised)[-n_last:], float)
    r = r[np.isfinite(r)]
    return float((r.sum() + k0 * ic0) / (len(r) + k0))
