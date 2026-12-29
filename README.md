# Smart Portfolio Optimizer (India)

A Streamlit app that builds and backtests long-only portfolios of NSE stocks. It combines Black-Litterman expected returns, XGBoost views, constrained optimisation, an HRP baseline,
block-bootstrap Monte Carlo, and a walk-forward backtest with transaction costs.

## Quick start

```bash
git clone https://github.com/NamanSudhir/PortfolioOptimizer.git
cd PortfolioOptimizer
pip install -r requirements.txt
streamlit run app.py       # UI
python -m pytest -q        # 20 tests on synthetic data (no network)
```

## Layout
| Module | Role |
|---|---|
| `portfolio/data.py` | NSE universe, yfinance prices + volume, market caps |
| `portfolio/risk.py` | Ledoit-Wolf / sample / EWMA covariance, stats, metrics |
| `portfolio/black_litterman.py` | Equilibrium prior, Grinold-scaled ML views, posterior μ |
| `portfolio/optimizers.py` | Min-var, max-Sharpe (convex transform), utility, frontier, HRP |
| `portfolio/features.py` | 10 look-ahead-safe, cross-sectionally ranked features |
| `portfolio/forecaster.py` | XGBoost, purged walk-forward IC validation |
| `portfolio/backtest.py` | Walk-forward engine: refit, 1-day lag, costs, drift between rebalances |
| `portfolio/simulation.py` | Stationary block bootstrap Monte Carlo |
| `portfolio/pipeline.py` | Live-date expected-return estimation |
| `app.py` | Thin Streamlit UI (no logic) |

## How the ML plugs in
1. Features per stock/date (momentum 1/3/6/12-1m, vol 1m/3m, drawdown, RSI, volume trend, beta), rank-normalised across stocks.
2. XGBoost predicts the cross-sectional rank of the next-21-day return. Training rows are purged so no label window overlaps the prediction date.
3. Out-of-sample **rank IC** (walk-forward) measures real skill.
4. Scores become Black-Litterman views: `alpha = IC · σ · z · √12` (Grinold), with view confidence rising with IC. IC ≤ 0 ⇒ views ignored.
5. Max-Sharpe runs on the posterior μ, not the raw historical mean.

## Honest limits
- No point-in-time fundamentals (yfinance only gives today's snapshot, which would leak the future).
- Universe is today's listed stocks ⇒ survivorship bias; compare strategies to each other, not to live returns.
- With equal-weight market prior, "BL (prior)" reproduces equal weight by construction (sanity check); enable market-cap weights for a real prior.
- Realistic IC for this kind of model is ~0.02–0.05; report whatever the backtest shows.

Educational project, not investment advice.
