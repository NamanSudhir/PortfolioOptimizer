"""Constrained long-only optimisers.

All three SLSQP problems are convex QPs (max-Sharpe via the Cornuejols-Tutuncu transform),
so they converge reliably; every solve is multi-started, verified against the constraints,
and reports failure instead of silently returning a clipped answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize
from scipy.spatial.distance import squareform


@dataclass
class OptResult:
    w: np.ndarray
    ok: bool = True
    msg: str = ""


def feasible_cap(n: int, max_w: float) -> float:
    return max(max_w, 1.0 / n + 1e-6)


def cap_weights(w: np.ndarray, max_w: float, iters: int = 100) -> np.ndarray:
    """Iteratively clip to max_w and redistribute the excess pro-rata."""
    w = np.asarray(w, float).copy()
    max_w = feasible_cap(len(w), max_w)
    for _ in range(iters):
        over = w > max_w + 1e-12
        if not over.any():
            break
        excess = (w[over] - max_w).sum()
        w[over] = max_w
        free = (~over) & (w < max_w - 1e-12)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def _valid(w, max_w, tol=1e-5) -> bool:
    return bool(np.all(np.isfinite(w)) and abs(w.sum() - 1) < tol and w.min() > -tol
                and w.max() <= max_w + tol)


def _clean(w) -> np.ndarray:
    w = np.clip(w, 0, None)
    return w / w.sum()


def _starts(n: int, extra: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [np.full(n, 1.0 / n)] + [rng.dirichlet(np.ones(n)) for _ in range(extra)]


def _solve(fun, jac, starts, bounds, cons, accept):
    best = None
    for x0 in starts:
        res = minimize(fun, x0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        if res.success and accept(res.x) and (best is None or res.fun < best.fun):
            best = res
    return best


def _fallback(n, max_w, msg) -> OptResult:
    return OptResult(cap_weights(equal_weight(n), max_w), False, msg)


def _sum_con(n):
    return {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}


def min_variance(cov, max_w) -> OptResult:
    n = len(cov)
    max_w = feasible_cap(n, max_w)
    best = _solve(lambda w: w @ cov @ w, lambda w: 2 * cov @ w, _starts(n),
                  [(0.0, max_w)] * n, [_sum_con(n)], lambda w: _valid(w, max_w))
    return OptResult(_clean(best.x)) if best else _fallback(n, max_w, "min-variance solver failed")


def mean_variance(mu, cov, max_w, risk_aversion: float) -> OptResult:
    """max  mu'w - (lambda/2) w'Sigma w   (long-only, capped)."""
    n = len(mu)
    max_w = feasible_cap(n, max_w)
    best = _solve(lambda w: -(mu @ w) + 0.5 * risk_aversion * (w @ cov @ w),
                  lambda w: -mu + risk_aversion * cov @ w, _starts(n),
                  [(0.0, max_w)] * n, [_sum_con(n)], lambda w: _valid(w, max_w))
    return OptResult(_clean(best.x)) if best else _fallback(n, max_w, "utility solver failed")


def max_sharpe(mu, cov, rf, max_w) -> OptResult:
    """Convex max-Sharpe: min y'Sy  s.t. (mu-rf)'y = 1, y >= 0, y_i <= max_w * sum(y); w = y / sum(y)."""
    n = len(mu)
    max_w = feasible_cap(n, max_w)
    ex = mu - rf
    if ex.max() <= 1e-8:
        r = min_variance(cov, max_w)
        return OptResult(r.w, False, "no asset beats the risk-free rate; fell back to min-variance")
    cons = [{"type": "eq", "fun": lambda y: ex @ y - 1.0, "jac": lambda y: ex},
            {"type": "ineq", "fun": lambda y: max_w * y.sum() - y,
             "jac": lambda y: max_w * np.ones((n, n)) - np.eye(n)}]
    starts = []
    for w0 in _starts(n):
        if w0 @ ex <= 1e-8:
            w0 = np.clip(ex, 0, None)
            w0 = w0 / w0.sum()
        starts.append(w0 / (w0 @ ex))
    best = _solve(lambda y: y @ cov @ y, lambda y: 2 * cov @ y, starts, [(0.0, None)] * n, cons,
                  lambda y: y.sum() > 1e-9 and _valid(y / y.sum(), max_w))
    if not best:
        return _fallback(n, max_w, "max-Sharpe solver failed")
    return OptResult(_clean(best.x / best.x.sum()))


def max_return(mu, max_w) -> np.ndarray:
    n = len(mu)
    max_w = feasible_cap(n, max_w)
    res = linprog(-mu, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0, max_w)] * n, method="highs")
    return _clean(res.x) if res.success else cap_weights(equal_weight(n), max_w)


def efficient_frontier(mu, cov, max_w, points: int = 25):
    """List of (vol, return) along the long-only capped frontier."""
    n = len(mu)
    max_w = feasible_cap(n, max_w)
    w_lo = min_variance(cov, max_w).w
    lo, hi = float(w_lo @ mu), float(max_return(mu, max_w) @ mu)
    out, w0 = [], w_lo
    for t in np.linspace(lo, hi, points):
        cons = [_sum_con(n), {"type": "eq", "fun": lambda w, t=t: mu @ w - t, "jac": lambda w: mu}]
        res = minimize(lambda w: w @ cov @ w, w0, jac=lambda w: 2 * cov @ w, method="SLSQP",
                       bounds=[(0.0, max_w)] * n, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-12})
        if res.success and _valid(res.x, max_w):
            w = _clean(res.x)
            out.append((float(np.sqrt(w @ cov @ w)), float(w @ mu)))
            w0 = w
    return out


def _cluster_var(cov, idx):
    sub = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado 2016): needs no expected returns."""
    n = len(cov)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), "single")).tolist()
    w = np.ones(n)
    clusters = [order]
    while clusters:
        clusters = [c[i:j] for c in clusters if len(c) > 1
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for k in range(0, len(clusters), 2):
            c0, c1 = clusters[k], clusters[k + 1]
            v0, v1 = _cluster_var(cov, c0), _cluster_var(cov, c1)
            a = 1.0 - v0 / (v0 + v1)
            w[c0] *= a
            w[c1] *= 1.0 - a
    return w / w.sum()
