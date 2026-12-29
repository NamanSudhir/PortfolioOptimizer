"""Walk-forward backtest: refit on trailing data only, rebalance, pay costs, compare strategies.

Timing: information is taken up to the close of day p, trades execute at the close of day p+1
(one-day lag). Between rebalances positions drift (buy-and-hold); each rebalance pays
`cost_bps` on traded notional. Asset universe at each date = stocks with a full estimation
window of data, which limits (but cannot remove) survivorship bias.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .black_litterman import bl_expected_returns, implied_risk_aversion
from .features import build_feature_panel
from .forecaster import fit_model, ic_estimate, rank_ic, score_assets
from .optimizers import cap_weights, equal_weight, feasible_cap, hrp_weights, max_sharpe, min_variance
from .risk import TRADING_DAYS, estimate_inputs, pct, performance_metrics

BT_STRATEGIES = ["Equal Weight", "Min Volatility", "HRP", "Max Sharpe (hist μ)",
                 "Black-Litterman (prior)", "Black-Litterman + XGBoost"]


@dataclass
class BacktestConfig:
    est_window: int = 756
    rebalance_every: int = 21
    cost_bps: float = 10.0
    max_w: float = 0.30
    rf: float = 0.07
    cov_method: str = "Ledoit-Wolf"
    tau: float = 0.05
    conf_scale: float = 15.0
    use_ml: bool = True
    ml_step: int = 5
    min_train_dates: int = 80
    xgb_params: dict | None = field(default=None)


def simulate_weights(close: pd.DataFrame, trade_pos, weights, cost_bps: float = 0.0):
    """Wealth curve for target weights traded at `trade_pos`, buy-and-hold in between.

    Returns (wealth Series starting at the first trade date, per-rebalance turnover array).
    """
    px = close.values.astype(float)
    n = px.shape[1]
    wealth, w_drift, pieces, turns = 1.0, np.zeros(n), [], []
    for k, (t0, w) in enumerate(zip(trade_pos, weights)):
        t1 = trade_pos[k + 1] if k + 1 < len(trade_pos) else len(px) - 1
        turn = float(np.abs(w - w_drift).sum())
        turns.append(turn)
        wealth *= 1.0 - cost_bps / 1e4 * turn
        seg = pd.DataFrame(px[t0:t1 + 1] / px[t0]).ffill().fillna(1.0).values
        path = wealth * (seg @ w)
        pieces.append(pd.Series(path, index=close.index[t0:t1 + 1]))
        wealth, g = float(path[-1]), seg[-1]
        w_drift = w * g / (w @ g)
    curve = pd.concat([p.iloc[:-1] for p in pieces[:-1]] + [pieces[-1]])
    return curve, np.array(turns)


def _expand(w_small: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    w = np.zeros(n)
    w[cols] = w_small
    return w


def run_walk_forward(close: pd.DataFrame, volume: pd.DataFrame | None, bench: pd.Series,
                     cfg: BacktestConfig, progress=None) -> dict:
    close = close.sort_index().astype(float)
    idx, tickers, n_all = close.index, np.array(close.columns), close.shape[1]
    rets = pct(close)
    bench = bench.reindex(idx).ffill()
    bench_ret = pct(bench)
    rebal = list(range(cfg.est_window, len(idx) - 2, cfg.rebalance_every))
    if len(rebal) < 3:
        raise ValueError("Not enough history for a walk-forward backtest: need more than "
                         f"{cfg.est_window + 3 * cfg.rebalance_every} trading days "
                         "(raise 'History (yrs)' or shorten the estimation window).")

    panel = (build_feature_panel(close, volume, bench, horizon=cfg.rebalance_every)
             if cfg.use_ml else None)
    weights = {s: [] for s in BT_STRATEGIES}
    used, realised, ic_used, ml_on, prev = [], [], [], [], None

    for k, p in enumerate(rebal):
        if progress:
            progress(k / len(rebal), f"Rebalance {k + 1}/{len(rebal)} · {idx[p]:%b %Y}")
        R = rets.iloc[p - cfg.est_window + 1:p + 1]
        ok = R.notna().all().values & close.iloc[p].notna().values & close.iloc[p + 1].notna().values
        cols = np.flatnonzero(ok)
        if len(cols) < 5:
            continue
        names = tickers[cols]
        mu_h, cov = estimate_inputs(R.iloc[:, cols], cfg.cov_method)
        m, mw = len(cols), feasible_cap(len(cols), cfg.max_w)

        if prev is not None:                         # realised IC of last rebalance's scores
            p0, s0 = prev
            realised.append((idx[p], rank_ic(s0.values, (close.iloc[p] / close.iloc[p0] - 1.0)[s0.index].values)))

        delta = implied_risk_aversion(bench_ret.iloc[p - cfg.est_window + 1:p + 1], cfg.rf)
        w_mkt = equal_weight(m)
        prior = bl_expected_returns(cov, w_mkt, delta, cfg.rf)
        post, ic_est, scores = prior, 0.0, None
        if panel is not None:
            model = fit_model(panel, p, cfg.ml_step, cfg.min_train_dates, cfg.xgb_params)
            if model is not None:
                scores = score_assets(model, panel, p, names)
                ic_est = ic_estimate([r for _, r in realised])
                post = bl_expected_returns(cov, w_mkt, delta, cfg.rf, scores.values, ic_est,
                                           cfg.tau, cfg.conf_scale, cfg.rebalance_every)
                prev = (p, scores)
        ic_used.append((idx[p], ic_est))

        small = {
            "Equal Weight": cap_weights(equal_weight(m), mw),
            "Min Volatility": min_variance(cov, mw).w,
            "HRP": cap_weights(hrp_weights(cov), mw),
            "Max Sharpe (hist μ)": max_sharpe(mu_h, cov, cfg.rf, mw).w,
            "Black-Litterman (prior)": max_sharpe(prior["mu"], cov, cfg.rf, mw).w,
            "Black-Litterman + XGBoost": max_sharpe(post["mu"], cov, cfg.rf, mw).w,
        }
        for s in BT_STRATEGIES:
            weights[s].append(_expand(small[s], cols, n_all))
        used.append(p + 1)

    if len(used) < 3:
        raise ValueError("Too few usable rebalance dates (check data coverage).")
    wealth, turnover, metrics = {}, {}, []
    strategies = [s for s in BT_STRATEGIES if cfg.use_ml or s != "Black-Litterman + XGBoost"]
    for s in strategies:
        wealth[s], t = simulate_weights(close, used, weights[s], cfg.cost_bps)
        turnover[s] = t
    b = bench.iloc[used[0]:]
    wealth["Nifty 50"] = b / b.iloc[0]
    wdf = pd.DataFrame(wealth).dropna()
    for s in wdf.columns:
        row = {"Strategy": s, **performance_metrics(wdf[s], cfg.rf)}
        row["Avg turnover / rebalance (%)"] = float(turnover[s][1:].mean() * 100) if s in turnover else float("nan")
        row["Final ₹1 →"] = float(wdf[s].iloc[-1])
        metrics.append(row)
    return dict(
        wealth=wdf, metrics=pd.DataFrame(metrics),
        weights={s: pd.DataFrame(np.array(weights[s]), index=idx[used], columns=tickers) for s in strategies},
        ic_used=pd.Series(dict(ic_used)), realised_ic=pd.Series(dict(realised), dtype=float),
        n_rebalances=len(used), cfg=cfg)
