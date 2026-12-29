import numpy as np
import pandas as pd
import pytest

from portfolio.backtest import BacktestConfig, run_walk_forward, simulate_weights
from portfolio.black_litterman import bl_expected_returns, implied_risk_aversion, market_weights
from portfolio.features import FEATURES, build_feature_panel
from portfolio.forecaster import fit_model, rank_ic, score_assets, summarize_ic, walk_forward_ic
from portfolio.optimizers import (cap_weights, efficient_frontier, hrp_weights, max_return,
                                  max_sharpe, mean_variance, min_variance)
from portfolio.risk import estimate_inputs
from portfolio.simulation import stationary_bootstrap


def make_prices(n_assets=25, n_days=1900, seed=0):
    """Synthetic market: a common factor + persistent per-asset drift (so momentum has some signal)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    mkt = rng.normal(0.0004, 0.01, n_days)
    drift = np.zeros((n_days, n_assets))
    d = rng.normal(0, 0.0004, n_assets)
    for t in range(n_days):
        d = 0.995 * d + rng.normal(0, 0.00012, n_assets)
        drift[t] = d
    beta = rng.uniform(0.6, 1.4, n_assets)
    r = mkt[:, None] * beta + drift + rng.normal(0, 0.012, (n_days, n_assets))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx,
                         columns=[f"S{i}.NS" for i in range(n_assets)])
    vol = pd.DataFrame(rng.integers(1e5, 1e6, (n_days, n_assets)).astype(float), index=idx, columns=close.columns)
    bench = pd.Series(100 * np.exp(np.cumsum(mkt)), index=idx)
    return close, vol, bench


@pytest.fixture(scope="module")
def market():
    return make_prices()


@pytest.fixture(scope="module")
def inputs(market):
    close, _, _ = market
    rets = (close / close.shift(1) - 1).dropna()
    return estimate_inputs(rets.iloc[-756:], "Ledoit-Wolf")


# ---------------- optimisers ----------------
def check_w(w, cap):
    assert abs(w.sum() - 1) < 1e-6 and w.min() >= -1e-8 and w.max() <= cap + 1e-5


@pytest.mark.parametrize("cap", [0.1, 0.3, 1.0])
def test_optimisers_respect_constraints(inputs, cap):
    mu, cov = inputs
    for r in (min_variance(cov, cap), max_sharpe(mu, cov, 0.07, cap), mean_variance(mu, cov, cap, 3.0)):
        assert r.ok, r.msg
        check_w(r.w, cap)
    check_w(max_return(mu, cap), cap)
    check_w(cap_weights(hrp_weights(cov), cap), cap)


def test_min_vol_beats_equal_weight(inputs):
    _, cov = inputs
    w = min_variance(cov, 0.3).w
    eq = np.full(len(cov), 1 / len(cov))
    assert w @ cov @ w <= eq @ cov @ eq + 1e-9


def test_max_sharpe_beats_equal_weight_in_sample(inputs):
    mu, cov = inputs
    rf = 0.0
    w = max_sharpe(mu, cov, rf, 0.3).w
    eq = np.full(len(mu), 1 / len(mu))
    s = lambda x: (x @ mu - rf) / np.sqrt(x @ cov @ x)
    assert s(w) >= s(eq) - 1e-9


def test_max_sharpe_flags_when_nothing_beats_rf(inputs):
    mu, cov = inputs
    r = max_sharpe(mu * 0 - 0.5, cov, 0.07, 0.3)
    assert not r.ok


def test_infeasible_cap_is_relaxed(inputs):
    _, cov = inputs
    r = min_variance(cov, 0.01)   # 25 * 0.01 < 1 -> auto-relaxed to 1/n
    assert r.ok
    assert abs(r.w.sum() - 1) < 1e-6


def test_frontier_is_monotone(inputs):
    mu, cov = inputs
    fr = efficient_frontier(mu, cov, 0.3, points=12)
    assert len(fr) >= 8
    rets = [p[1] for p in fr]
    assert all(b >= a - 1e-9 for a, b in zip(rets, rets[1:]))


def test_hrp_valid(inputs):
    _, cov = inputs
    w = hrp_weights(cov)
    assert abs(w.sum() - 1) < 1e-9 and (w > 0).all()


# ---------------- Black-Litterman ----------------
def test_bl_prior_only_and_no_skill(inputs):
    _, cov = inputs
    n = len(cov)
    w = np.full(n, 1 / n)
    base = bl_expected_returns(cov, w, 2.5, 0.07)
    assert np.allclose(base["mu"], base["pi"]) and (base["alpha"] == 0).all()
    z = np.random.default_rng(0).normal(size=n)
    no_skill = bl_expected_returns(cov, w, 2.5, 0.07, z, ic=0.0)
    assert np.allclose(no_skill["mu"], base["mu"])


def test_bl_views_tilt_in_score_direction(inputs):
    _, cov = inputs
    n = len(cov)
    w = np.full(n, 1 / n)
    z = np.linspace(-2, 2, n)
    base = bl_expected_returns(cov, w, 2.5, 0.07)["mu"]
    post = bl_expected_returns(cov, w, 2.5, 0.07, z, ic=0.05)["mu"]
    assert np.corrcoef(post - base, z)[0, 1] > 0.9
    stronger = bl_expected_returns(cov, w, 2.5, 0.07, z, ic=0.08)["mu"]
    assert np.abs(stronger - base).sum() > np.abs(post - base).sum()


def test_helpers():
    assert implied_risk_aversion(pd.Series([0.0] * 10), 0.07) == 2.5
    caps = pd.Series({"A": 3.0, "B": 1.0})
    assert np.allclose(market_weights(caps, ["A", "B"]), [0.75, 0.25])
    assert np.allclose(market_weights(None, ["A", "B"]), [0.5, 0.5])


# ---------------- simulation ----------------
def test_bootstrap_shape_and_recentering():
    r = np.random.default_rng(1).normal(0.001, 0.01, 2000)
    out = stationary_bootstrap(r, 1, 100.0, sims=4000, drift=0.0)
    assert out.shape == (4000,) and (out > 0).all()
    assert abs(np.median(out) - 100) < 3       # re-centred on zero drift
    up = stationary_bootstrap(r, 1, 100.0, sims=4000)
    assert np.median(up) > np.median(out)


# ---------------- features / no look-ahead ----------------
def test_features_have_no_lookahead(market):
    close, vol, bench = market
    cut = 1500
    p1 = build_feature_panel(close, vol, bench, 21)
    c2, v2 = close.copy(), vol.copy()
    c2.iloc[cut:] *= np.random.default_rng(5).uniform(0.5, 2.0, c2.iloc[cut:].shape)
    p2 = build_feature_panel(c2, v2, bench, 21)
    a, b = p1.pos < cut, p2.pos < cut
    assert a.sum() == b.sum() > 0
    assert np.allclose(p1.X[a], p2.X[b])
    assert p1.X.shape[1] == len(FEATURES)


def test_forecaster_training_is_purged(market):
    close, vol, bench = market
    panel = build_feature_panel(close, vol, bench, 21)
    from portfolio.forecaster import _train_idx
    anchor = 1200
    idx = _train_idx(panel, anchor, 5)
    assert (panel.pos[idx] + 21 <= anchor).all()


def test_forecaster_finds_signal_and_walk_forward_runs(market):
    close, vol, bench = market
    panel = build_feature_panel(close, vol, bench, 21)
    model = fit_model(panel, len(close) - 1, 5, 80)
    assert model is not None
    s = score_assets(model, panel, len(close) - 1, close.columns)
    assert abs(s.mean()) < 1e-6 and len(s) == close.shape[1]
    wf = walk_forward_ic(panel, 5, 63, 80, max_anchors=8)
    summ = summarize_ic(wf.ic, 21, 5)
    assert summ["n"] > 50 and np.isfinite(summ["mean_ic"])
    assert wf.importance is not None and abs(wf.importance.sum() - 1) < 1e-3


def test_rank_ic():
    a = np.arange(20.0)
    assert rank_ic(a, a) == pytest.approx(1.0)
    assert rank_ic(a, -a) == pytest.approx(-1.0)


# ---------------- backtest ----------------
def test_simulate_weights_costs_and_drift():
    idx = pd.bdate_range("2020-01-01", periods=60)
    close = pd.DataFrame({"A": np.linspace(100, 160, 60), "B": np.full(60, 100.0)}, index=idx)
    w = np.array([0.5, 0.5])
    free, t0 = simulate_weights(close, [0, 30], [w, w], cost_bps=0)
    paid, t1 = simulate_weights(close, [0, 30], [w, w], cost_bps=50)
    assert len(free) == 60 and free.is_monotonic_increasing
    assert paid.iloc[-1] < free.iloc[-1]
    assert t0[0] == pytest.approx(1.0) and t0[1] > 0     # initial buy, then rebalance back from drift


def test_walk_forward_end_to_end(market):
    close, vol, bench = market
    cfg = BacktestConfig(est_window=504, rebalance_every=21, cost_bps=10, max_w=0.25, rf=0.05,
                         ml_step=5, min_train_dates=60)
    out = run_walk_forward(close, vol, bench, cfg)
    m = out["metrics"].set_index("Strategy")
    assert {"Equal Weight", "HRP", "Black-Litterman + XGBoost", "Nifty 50"} <= set(m.index)
    assert out["wealth"].notna().all().all() and out["n_rebalances"] > 30
    assert np.isfinite(m["Sharpe"]).all()
    for s, wdf in out["weights"].items():
        assert np.allclose(wdf.sum(axis=1), 1.0, atol=1e-6), s
        assert wdf.max().max() <= 0.25 + 1e-4, s
    assert out["ic_used"].notna().all()


def test_walk_forward_too_short_raises(market):
    close, vol, bench = market
    with pytest.raises(ValueError):
        run_walk_forward(close.iloc[:600], vol.iloc[:600], bench.iloc[:600], BacktestConfig())
