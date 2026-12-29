# streamlit run app.py
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from portfolio import data as D
from portfolio.backtest import BacktestConfig, run_walk_forward, simulate_weights
from portfolio.black_litterman import market_weights
from portfolio.optimizers import (cap_weights, efficient_frontier, equal_weight, feasible_cap,
                                  hrp_weights, max_sharpe, mean_variance, min_variance)
from portfolio.pipeline import MU_BL, MU_BL_ML, MU_HIST, MU_METHODS, estimate_expected_returns
from portfolio.risk import (COV_METHODS, HAS_LW, TRADING_DAYS, estimate_inputs, pct,
                            performance_metrics, portfolio_stats)
from portfolio.simulation import stationary_bootstrap

st.set_page_config(page_title="Smart Portfolio Optimizer (India)", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

MAX_STOCKS = 60
REBALANCE_DAYS = 21


# ---------- cached data access ----------
@st.cache_data(show_spinner=False)
def get_universe(refresh_count: int, uploaded_bytes):
    return D.load_universe(refresh_count == 0, uploaded_bytes)


@st.cache_data(ttl=3600, show_spinner=False)
def get_market_data(tickers: tuple, years: int):
    return D.download_market_data(tickers, years)


@st.cache_data(ttl=3600, show_spinner=False)
def get_benchmark(years: int):
    return D.download_benchmark(years)


@st.cache_data(ttl=86400, show_spinner=False)
def get_mcaps(tickers: tuple):
    return D.fetch_market_caps(tickers)


def inr(x):
    return f"₹{x:,.0f}"


# ---------- sidebar ----------
st.title("📈 Smart Portfolio Optimizer — Indian Equities")
st.caption("Black-Litterman expected returns with XGBoost views · constrained optimisation · "
           "walk-forward backtesting")

if "refresh_count" not in st.session_state:
    st.session_state.refresh_count = 0

with st.sidebar:
    st.header("⚙️ Configuration")
    investment = st.number_input("💰 Investment Amount (₹)", min_value=1000.0, max_value=1e10,
                                 value=100000.0, step=10000.0, format="%.2f")
    risk_profile = st.selectbox("🎯 Risk Appetite", ["Low", "Medium", "High"], index=1,
                                help="Low: min volatility | Medium: max Sharpe | High: mean-variance "
                                     "utility with the risk-aversion below (not raw max-return)")
    c1, c2 = st.columns(2)
    hist_years = c1.slider("History (yrs)", 1, 15, 10,
                           help="Estimation data. The XGBoost views and the backtest need ~6+ years.")
    horizon = c2.slider("Horizon (yrs)", 1, 10, 5, help="Monte Carlo projection length")
    rf_pct = st.number_input("Risk-free rate (% p.a.)", 0.0, 15.0, 7.0, 0.1,
                             help="~10-yr G-Sec yield is a common proxy")
    max_w_pct = st.slider("Max weight per stock (%)", 5, 100, 30, 5)

    st.subheader("🧠 Expected returns")
    mu_method = st.selectbox("Method", MU_METHODS, index=0,
                             help="Raw historical means overfit badly. Black-Litterman starts from "
                                  "market-implied returns and tilts them with the XGBoost forecasts "
                                  "in proportion to their out-of-sample skill (IC).")
    cov_method = st.selectbox("Covariance", COV_METHODS if HAS_LW else COV_METHODS[1:], index=0)
    with st.expander("Advanced"):
        tau = st.slider("BL τ (prior uncertainty)", 0.01, 0.20, 0.05, 0.01)
        conf_scale = st.slider("ML view strength", 0.0, 30.0, 15.0, 1.0,
                               help="View confidence = IC × this (capped). 0 → ignore the ML views.")
        risk_aversion = st.slider("Risk aversion λ (High profile)", 0.5, 10.0, 2.0, 0.5)
        cost_bps = st.slider("Transaction cost (bps per trade)", 0, 50, 10, 1)
        use_mcap = st.checkbox("Market-cap weights for the BL prior (slower)", value=False,
                               help="Otherwise the prior uses equal market weights.")
        recentre = st.checkbox("Re-centre Monte Carlo drift on the expected return", value=True,
                               help="Removes the in-sample optimism of the historical mean.")

    st.divider()
    st.subheader("📊 Stock Universe")
    up = st.file_uploader("Custom ticker CSV (optional)", type="csv",
                          help="Needs a SYMBOL column; NAME OF COMPANY / SERIES optional")
    universe, source, warns = get_universe(st.session_state.refresh_count, up.getvalue() if up else None)
    for wmsg in warns:
        st.warning(wmsg)
    cc1, cc2 = st.columns([3, 1])
    cc1.caption(f"{len(universe):,} stocks · source: {source}")
    if cc2.button("🔄", help="Re-download the NSE list"):
        st.session_state.refresh_count += 1
        st.rerun()

    preset = st.selectbox("Preset", ["Pick manually", "Nifty 50"],
                          help="Nifty 50 = today's constituents → survivorship bias in backtests")
    label_to_ticker = dict(zip(universe["LABEL"], universe["TICKER"]))
    sym_to_label = dict(zip(universe["SYMBOL"], universe["LABEL"]))
    default_labels = ([sym_to_label[s] for s in D.NIFTY50 if s in sym_to_label][:MAX_STOCKS]
                      if preset == "Nifty 50" else [])
    selected = st.multiselect("Search & select stocks", options=universe["LABEL"].tolist(),
                              default=default_labels, key=f"ms_{preset}_{source}",
                              help="Type a symbol or company name to filter")
    extra = st.text_input("Extra tickers (comma-separated)", placeholder="e.g. KPITTECH, 500325.BO",
                          help="Any Yahoo Finance ticker. '.NS' is added if no suffix is given.")
    tickers = [label_to_ticker[l] for l in selected]
    tickers += [D.to_yahoo_ticker(t) for t in extra.split(",") if t.strip()]
    tickers = list(dict.fromkeys(tickers))
    st.caption(f"Selected: {len(tickers)} stocks (max {MAX_STOCKS})")

    st.divider()
    run = st.button("🚀 Optimize Portfolio", type="primary", width="stretch")

# ---------- compute ----------
if run:
    if len(tickers) < 2:
        st.error("Select at least 2 stocks.")
        st.stop()
    if len(tickers) > MAX_STOCKS:
        st.error(f"Please select at most {MAX_STOCKS} stocks.")
        st.stop()
    st.session_state.pop("bt", None)

    with st.spinner("Downloading market data..."):
        raw_close, raw_vol = get_market_data(tuple(tickers), hist_years)
        if raw_close.empty:
            st.error("Failed to download data. Check tickers / internet connection.")
            st.stop()
        bench = get_benchmark(hist_years)
    missing = [t for t in tickers if t not in raw_close.columns]
    close_full, dropped = D.clean_prices(raw_close)
    if missing:
        st.warning("No data found for: " + ", ".join(missing))
    if dropped:
        st.warning("Dropped (too little history for this window): " + ", ".join(dropped))
    window = close_full.dropna()                       # complete rows only, for mu / covariance
    if window.shape[1] < 2:
        st.error("Fewer than 2 usable stocks after cleaning.")
        st.stop()
    returns = pct(window).iloc[1:].replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 120:
        st.error("Not enough overlapping history (need ≥ 120 trading days).")
        st.stop()
    vol_full = raw_vol.reindex(index=close_full.index, columns=close_full.columns)

    names = list(window.columns)
    n = len(names)
    rf, max_w = rf_pct / 100, max_w_pct / 100
    if max_w * n < 1:
        max_w = feasible_cap(n, max_w)
        st.warning(f"Max weight raised to {max_w*100:.1f}% (needed to be feasible with {n} stocks).")

    mu_hist, cov = estimate_inputs(returns, cov_method)
    w_mkt = market_weights(get_mcaps(tuple(names)) if use_mcap else None, names)
    bench_ret = pct(bench.reindex(window.index).ffill()).dropna()

    with st.spinner("Estimating expected returns (Black-Litterman" +
                    (" + training XGBoost with walk-forward validation" if mu_method == MU_BL_ML else "") + ")..."):
        est = estimate_expected_returns(mu_method, names, mu_hist, cov, rf, bench_ret, close_full, vol_full,
                                        bench, w_mkt, tau=tau, conf_scale=conf_scale, horizon=REBALANCE_DAYS)
    mu = est.mu

    with st.spinner("Optimizing..."):
        strategies, opt_notes = {}, []

        def add(name, r):
            strategies[name] = r.w
            if not r.ok:
                opt_notes.append(f"{name}: {r.msg}")

        add("Minimum Volatility", min_variance(cov, max_w))
        add("Maximum Sharpe", max_sharpe(mu, cov, rf, max_w))
        add("Mean-Variance Utility", mean_variance(mu, cov, max_w, risk_aversion))
        strategies["HRP"] = cap_weights(hrp_weights(cov), max_w)
        strategies["Equal Weight"] = equal_weight(n)
        if mu_method != MU_HIST:
            add("Max Sharpe (historical μ)", max_sharpe(mu_hist, cov, rf, max_w))
        chosen = {"Low": "Minimum Volatility", "Medium": "Maximum Sharpe",
                  "High": "Mean-Variance Utility"}[risk_profile]

        trade_pos = list(range(0, len(window) - 1, REBALANCE_DAYS))
        rows, cums = [], {}
        for name, w in strategies.items():
            r_, v_, s_ = portfolio_stats(w, mu, cov, rf)
            cum, turns = simulate_weights(window, trade_pos, [w] * len(trade_pos), cost_bps)
            cums[name] = cum
            pm = performance_metrics(cum, rf)
            rows.append({"Strategy": name, "Expected Return (%)": r_ * 100, "Volatility (%)": v_ * 100,
                         "Sharpe": s_, "In-sample CAGR (%)": pm["CAGR (%)"],
                         "Max Drawdown (%)": pm["Max Drawdown (%)"]})
        comparison = pd.DataFrame(rows)

        w_sel = strategies[chosen]
        port_log = np.log1p(returns.values @ w_sel)
        drift = float(w_sel @ mu - 0.5 * w_sel @ cov @ w_sel) if recentre else None
        mc = stationary_bootstrap(port_log, horizon, investment, drift=drift)

        frontier = efficient_frontier(mu, cov, max_w)
        rng = np.random.default_rng(0)
        rand_w = rng.dirichlet(np.ones(n), size=3000)
        rand_w = rand_w[(rand_w <= max_w).all(axis=1)]
        rand_pts = [(np.sqrt(x @ cov @ x), x @ mu) for x in rand_w]

    st.session_state["res"] = dict(
        names=names, strategies=strategies, chosen=chosen, comparison=comparison, cums=cums, mc=mc,
        frontier=frontier, rand_pts=rand_pts, bench=bench, last_prices=window.iloc[-1],
        investment=investment, horizon=horizon, rf=rf, mu=mu, mu_hist=mu_hist, cov=cov, est=est,
        opt_notes=opt_notes, cov_method=cov_method, n_days=len(returns), start=returns.index[0],
        end=returns.index[-1], max_w=max_w, cost_bps=cost_bps, recentre=recentre, tau=tau,
        conf_scale=conf_scale, close_full=close_full, vol_full=vol_full)

# ---------- display ----------
res = st.session_state.get("res")
if not res:
    st.markdown("""
### 👋 How to use
1. Search and pick any NSE-listed stocks in the sidebar (or add extra tickers, incl. BSE `.BO`)
2. Set amount, risk appetite, history window (10 yrs recommended for the ML views) and max weight per stock
3. Click **Optimize Portfolio**

**What's under the hood:** market-implied (Black-Litterman) returns tilted by an XGBoost cross-sectional
forecaster, constrained long-only optimisation, HRP as a return-free baseline, block-bootstrap Monte Carlo,
and a walk-forward backtest with transaction costs that tests whether any of it adds out-of-sample value.
""")
    st.stop()

names, strategies, chosen = res["names"], res["strategies"], res["chosen"]
w = strategies[chosen]
inv, horizon, rf = res["investment"], res["horizon"], res["rf"]
mu, mu_hist, cov, est, mc = res["mu"], res["mu_hist"], res["cov"], res["est"], res["mc"]
ret, vol, sharpe = portfolio_stats(w, mu, cov, rf)
p5, p25, p50, p75, p95 = np.percentile(mc, [5, 25, 50, 75, 95])

st.success(f"✅ Selected: **{chosen} Portfolio** · {len(names)} stocks · "
           f"data {res['start']:%d %b %Y} → {res['end']:%d %b %Y} · μ: {est.method} · "
           f"covariance: {res['cov_method']}")
for note in est.notes + res["opt_notes"]:
    st.warning(note)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Expected Return (p.a., arithmetic)", f"{ret*100:.2f}%")
m2.metric("Volatility (p.a.)", f"{vol*100:.2f}%")
m3.metric("Sharpe Ratio", f"{sharpe:.2f}")
m4.metric("Median Final Value", inr(p50), delta=f"{(p50/inv-1)*100:.1f}%",
          help=f"90% range: {inr(p5)} – {inr(p95)}")

t1, t2, t3, t4, t5, t6, t7, t8 = st.tabs([
    "📈 Allocation", "💰 Investment Breakdown", "🌐 Efficient Frontier", "🎲 Monte Carlo",
    "🧠 ML & Black-Litterman", "📉 In-sample vs Nifty", "🔬 Walk-forward Backtest", "🎯 All Strategies"])

alloc = pd.DataFrame({"Ticker": names, "Weight": w * 100})
alloc["Stock"] = alloc["Ticker"].str.replace(r"\.(NS|BO)$", "", regex=True)
alloc = alloc[alloc["Weight"] > 0.05].sort_values("Weight", ascending=False)

with t1:
    a, b = st.columns(2)
    fig = px.pie(alloc, values="Weight", names="Stock", hole=0.4, title="Portfolio Allocation",
                 color_discrete_sequence=px.colors.qualitative.Set3)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=500)
    a.plotly_chart(fig, width="stretch")
    fig = px.bar(alloc, x="Stock", y="Weight", color="Weight", color_continuous_scale="Blues",
                 title="Weight by Stock", labels={"Weight": "Allocation (%)"})
    fig.update_layout(height=500)
    b.plotly_chart(fig, width="stretch")
    ignored = len(names) - len(alloc)
    if ignored:
        st.caption(f"{ignored} stock(s) received ~0% weight and are hidden.")

with t2:
    last = res["last_prices"]
    df = pd.DataFrame({"Ticker": names, "Weight (%)": w * 100, "Target (₹)": w * inv,
                       "Last Price (₹)": last.reindex(names).values,
                       "Optimiser μ (% p.a.)": mu * 100, "Historical μ (% p.a.)": mu_hist * 100})
    df["Shares"] = np.floor(df["Target (₹)"] / df["Last Price (₹)"]).astype(int)
    df["Invested (₹)"] = df["Shares"] * df["Last Price (₹)"]
    df = df[df["Weight (%)"] > 0.05].sort_values("Weight (%)", ascending=False)
    st.dataframe(df.style.format({"Weight (%)": "{:.2f}", "Target (₹)": "₹{:,.0f}", "Last Price (₹)": "₹{:,.2f}",
                                  "Optimiser μ (% p.a.)": "{:.2f}", "Historical μ (% p.a.)": "{:.2f}",
                                  "Invested (₹)": "₹{:,.0f}"}),
                 width="stretch", hide_index=True, height=420)
    cash = inv - df["Invested (₹)"].sum()
    st.caption(f"Whole-share purchase uses {inr(df['Invested (₹)'].sum())}; leftover cash {inr(cash)}. "
               "Weights exclude taxes and impact cost.")

with t3:
    fig = go.Figure()
    rp = res["rand_pts"]
    if rp:
        fig.add_trace(go.Scatter(x=[p[0] * 100 for p in rp], y=[p[1] * 100 for p in rp], mode="markers",
                                 marker=dict(size=4, color="lightgray"), name="Random portfolios"))
    fr = res["frontier"]
    if fr:
        fig.add_trace(go.Scatter(x=[p[0] * 100 for p in fr], y=[p[1] * 100 for p in fr], mode="lines",
                                 line=dict(color="#636EFA", width=3), name="Efficient frontier"))
    for nm, ww in strategies.items():
        r_, v_, _ = portfolio_stats(ww, mu, cov, rf)
        fig.add_trace(go.Scatter(x=[v_ * 100], y=[r_ * 100], mode="markers+text", text=[nm],
                                 textposition="top center",
                                 marker=dict(size=18 if nm == chosen else 12,
                                             color="#00CC96" if nm == chosen else "#EF553B"), name=nm))
    fig.update_layout(title=f"Risk vs Return (μ: {est.method})", xaxis_title="Volatility (% p.a.)",
                      yaxis_title="Expected return (% p.a.)", height=550)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Long-only, max {res['max_w']*100:.0f}% per stock.")

with t4:
    c1, c2 = st.columns([2, 1])
    fig = go.Figure(go.Histogram(x=mc, nbinsx=60, marker_color="rgba(102,126,234,0.7)"))
    for v_, lab, col in [(p5, "5th", "red"), (p50, "Median", "green"), (p95, "95th", "red")]:
        fig.add_vline(x=v_, line_dash="dash", line_color=col, annotation_text=f"{lab}: {inr(v_)}")
    fig.update_layout(title=f"10,000 block-bootstrapped outcomes over {horizon} yr", height=480,
                      xaxis_title="Final value (₹)", yaxis_title="Frequency", showlegend=False)
    c1.plotly_chart(fig, width="stretch")
    with c2:
        st.metric("Median", inr(p50))
        st.metric("Best case (95th)", inr(p95), delta=f"{(p95/inv-1)*100:+.1f}%")
        st.metric("Worst case (5th)", inr(p5), delta=f"{(p5/inv-1)*100:+.1f}%")
        st.progress(float((mc > inv).mean()), text=f"{(mc > inv).mean()*100:.1f}% chance of profit")
        st.progress(float((mc > 2 * inv).mean()), text=f"{(mc > 2 * inv).mean()*100:.1f}% chance of doubling")
        st.caption(f"Loss at 5th pct (VaR): {inr(inv - p5)} · Expected shortfall (CVaR): "
                   f"{inr(inv - mc[mc <= p5].mean())}")
    st.info("Stationary block bootstrap (mean block 21 days) keeps volatility clustering. "
            + ("Drift is re-centred on the optimiser's expected return, so the in-sample optimism of the "
               "historical mean is removed." if res["recentre"] else
               "Drift is the historical mean, which inherits in-sample optimisation bias: treat as optimistic."))

with t5:
    st.markdown(f"**Expected-return method:** {est.method} · implied risk aversion δ = {est.delta:.2f}")
    if est.scores is None:
        st.info("No ML views in use. Pick *Black-Litterman + XGBoost views* in the sidebar to train the model.")
    else:
        s = est.ml_summary
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Mean rank IC (OOS)", f"{s['mean_ic']:.3f}")
        k2.metric("ICIR", f"{s['icir']:.2f}")
        k3.metric("t-stat (non-overlap)", f"{s['t_stat']:.2f}")
        k4.metric("Top–bottom quintile spread", f"{s['spread']*100:.2f}% / mo")
        k5.metric("IC used for views", f"{est.ic_est:.3f}")
        st.caption(f"{s['n']} out-of-sample dates from purged expanding-window refits ({s['n_independent']} "
                   "non-overlapping). IC used = out-of-sample IC shrunk toward a conservative 0.02 prior; "
                   "if it is ≤ 0 the views get zero weight.")
        a, b = st.columns(2)
        ic_s = est.ic_table["ic"].dropna()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ic_s.index, y=ic_s.values, marker_color="lightgray", name="IC"))
        fig.add_trace(go.Scatter(x=ic_s.index, y=ic_s.rolling(12, min_periods=3).mean(), name="12-obs mean",
                                 line=dict(color="#636EFA", width=3)))
        fig.update_layout(title="Out-of-sample rank IC by date", height=380, yaxis_title="Spearman IC")
        a.plotly_chart(fig, width="stretch")
        imp = est.importance.sort_values()
        fig = px.bar(imp, orientation="h", title="Feature importance (gain, last refit)",
                     labels={"value": "importance", "index": ""})
        fig.update_layout(height=380, showlegend=False)
        b.plotly_chart(fig, width="stretch")
    bl = pd.DataFrame({
        "Ticker": names,
        "ML score (z)": est.scores.values if est.scores is not None else np.nan,
        "Historical μ (%)": mu_hist * 100,
        "BL prior (%)": est.prior * 100,
        "ML alpha (%)": est.alpha * 100,
        "Posterior μ used (%)": mu * 100,
        "Weight (%)": w * 100}).sort_values("Weight (%)", ascending=False)
    st.dataframe(bl.style.format({c: "{:.2f}" for c in bl.columns if c != "Ticker"}),
                 width="stretch", hide_index=True, height=380)
    st.caption("Historical μ is the raw in-sample mean (what the original optimiser used). The posterior shrinks "
               "toward market-implied returns, which is what stabilises the weights.")

with t6:
    fig = go.Figure()
    styles = {chosen: dict(color="#667eea", width=3), "Equal Weight": dict(color="gray", dash="dot")}
    for nm in dict.fromkeys([chosen, "Equal Weight"]):
        c = res["cums"][nm]
        fig.add_trace(go.Scatter(x=c.index, y=c.values, name=nm, line=styles[nm]))
    bench = res["bench"]
    c0 = res["cums"][chosen]
    bb = bench.reindex(c0.index).ffill().dropna() if len(bench) else pd.Series(dtype=float)
    if len(bb):
        fig.add_trace(go.Scatter(x=bb.index, y=bb / bb.iloc[0], name="Nifty 50", line=dict(color="#EF553B", width=2)))
    fig.update_layout(title=f"Growth of ₹1 (monthly rebalance, {res['cost_bps']} bps costs) — IN-SAMPLE",
                      height=480, xaxis_title="Date", yaxis_title="Growth of ₹1", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    pm = performance_metrics(c0, rf)
    k1, k2, k3 = st.columns(3)
    k1.metric("In-sample CAGR", f"{pm['CAGR (%)']:.2f}%")
    k2.metric("Max Drawdown", f"{pm['Max Drawdown (%)']:.2f}%")
    if len(bb):
        k3.metric("Nifty 50 CAGR", f"{performance_metrics(bb / bb.iloc[0], rf)['CAGR (%)']:.2f}%")
    st.caption("In-sample: the weights were fit on this same period. The Walk-forward Backtest tab is the "
               "out-of-sample test; trust that one.")

with t7:
    st.markdown("Re-fits **everything** (covariance, Black-Litterman, XGBoost) on trailing data at each "
                "rebalance and trades the next day, paying costs. Nothing sees the future.")
    b1, b2, b3 = st.columns(3)
    est_win = b1.selectbox("Estimation window", [504, 756, 1008], index=1, format_func=lambda d: f"{d // 252} yrs")
    reb = b2.selectbox("Rebalance every", [21, 42, 63], index=0, format_func=lambda d: f"{d} trading days")
    use_ml = b3.checkbox("Include XGBoost strategy", value=True)
    if st.button("▶️ Run walk-forward backtest", type="primary"):
        cfg = BacktestConfig(est_window=est_win, rebalance_every=reb, cost_bps=res["cost_bps"],
                             max_w=res["max_w"], rf=rf, cov_method=res["cov_method"], tau=res["tau"],
                             conf_scale=res["conf_scale"], use_ml=use_ml)
        bar = st.progress(0.0, text="Starting...")
        try:
            st.session_state["bt"] = run_walk_forward(
                res["close_full"], res["vol_full"], res["bench"], cfg,
                progress=lambda f, t: bar.progress(min(float(f), 1.0), text=t))
        except ValueError as e:
            st.error(str(e))
        bar.empty()
    bt = st.session_state.get("bt")
    if bt:
        wd = bt["wealth"]
        fig = go.Figure()
        for col in wd.columns:
            fig.add_trace(go.Scatter(x=wd.index, y=wd[col], name=col,
                                     line=dict(width=3 if "XGBoost" in col else 1.6,
                                               dash="dot" if col == "Nifty 50" else "solid")))
        fig.update_layout(title=f"Out-of-sample growth of ₹1 · {bt['n_rebalances']} rebalances · "
                                f"{bt['cfg'].cost_bps:.0f} bps costs", height=500, hovermode="x unified",
                          yaxis_title="Growth of ₹1")
        st.plotly_chart(fig, width="stretch")
        mt = bt["metrics"].copy()
        st.dataframe(mt.style.format({c: "{:.2f}" for c in mt.columns if c != "Strategy"})
                     .background_gradient(subset=["Sharpe"], cmap="RdYlGn"),
                     width="stretch", hide_index=True)
        if len(bt["realised_ic"].dropna()):
            ric = bt["realised_ic"].dropna()
            st.caption(f"Realised out-of-sample IC of the XGBoost scores at rebalance: mean {ric.mean():.3f} "
                       f"over {len(ric)} rebalances (hit rate {(ric > 0).mean()*100:.0f}%). Views are scaled by a "
                       "trailing, shrunk version of this, never by the future.")
    st.warning("Survivorship bias: the universe is today's listed stocks (Nifty 50 preset = today's "
               "constituents), so every strategy is flattered relative to live trading. Compare strategies "
               "to each other, not to the absolute returns.")

with t8:
    comp = res["comparison"]
    st.dataframe(comp.style.format({c: "{:.2f}" for c in comp.columns if c != "Strategy"})
                 .background_gradient(subset=["Sharpe"], cmap="RdYlGn"), width="stretch", hide_index=True)
    st.caption("Expected return / Sharpe use the optimiser's μ (so 'Max Sharpe (historical μ)' is shown "
               "under the same μ for comparability). CAGR / drawdown are in-sample with monthly rebalancing and costs.")

st.divider()
st.info("⚠️ Educational use only. Past performance does not guarantee future results; this is not "
        "investment advice. Consult a SEBI-registered advisor before investing.")
