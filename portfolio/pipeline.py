"""Expected-return estimation for the live (single-date) optimisation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .black_litterman import bl_expected_returns, implied_risk_aversion
from .features import build_feature_panel
from .forecaster import (fit_model, ic_estimate, score_assets, summarize_ic, walk_forward_ic)

MU_BL_ML = "Black-Litterman + XGBoost views"
MU_BL = "Black-Litterman (prior only)"
MU_HIST = "Historical mean (raw)"
MU_METHODS = [MU_BL_ML, MU_BL, MU_HIST]


@dataclass
class ReturnsEstimate:
    method: str
    mu: np.ndarray                    # what the optimiser uses (total annual return)
    mu_hist: np.ndarray
    prior: np.ndarray                 # BL equilibrium return incl. rf
    alpha: np.ndarray
    scores: pd.Series | None
    ic_est: float
    delta: float
    ml_summary: dict = field(default_factory=dict)
    ic_table: pd.DataFrame | None = None
    importance: pd.Series | None = None
    notes: list = field(default_factory=list)


def estimate_expected_returns(method, names, mu_hist, cov, rf, bench_ret, close_full, volume_full,
                              bench, w_mkt, tau=0.05, conf_scale=15.0, horizon=21, ml_step=5,
                              xgb_params=None, max_anchors=16, min_dates=80) -> ReturnsEstimate:
    delta = implied_risk_aversion(bench_ret, rf)
    prior = bl_expected_returns(cov, w_mkt, delta, rf)
    est = ReturnsEstimate(method, prior["mu"], mu_hist, prior["pi"], np.zeros(len(names)),
                          None, 0.0, delta)
    if method == MU_HIST:
        est.mu = mu_hist
        return est
    if method == MU_BL:
        return est

    panel = build_feature_panel(close_full, volume_full, bench, horizon=horizon)
    last = len(close_full) - 1
    model = fit_model(panel, last, ml_step, min_dates, xgb_params)
    wf = walk_forward_ic(panel, ml_step, 63, min_dates, xgb_params, max_anchors)
    if model is None or wf.ic.empty:
        est.notes.append("Not enough history to train/validate the XGBoost model "
                         "(needs roughly 4+ years of data); using the Black-Litterman prior only.")
        return est
    est.ic_table, est.importance = wf.ic, wf.importance
    est.ml_summary = summarize_ic(wf.ic, horizon, ml_step)
    sub = wf.ic["ic"].dropna().iloc[::max(1, int(np.ceil(horizon / ml_step)))]
    est.ic_est = ic_estimate(sub.tolist(), n_last=24)
    est.scores = score_assets(model, panel, last, names)
    post = bl_expected_returns(cov, w_mkt, delta, rf, est.scores.values, est.ic_est,
                               tau, conf_scale, horizon)
    est.mu, est.alpha = post["mu"], post["alpha"]
    if est.ic_est <= 0:
        est.notes.append("Out-of-sample IC is not positive, so the ML views carry no weight.")
    return est
