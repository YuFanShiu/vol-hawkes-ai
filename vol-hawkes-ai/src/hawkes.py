"""Hawkes layer: turn daily returns into a self-exciting event stream, fit an
exponential-kernel Hawkes process by maximum likelihood, and read off the
conditional intensity lambda(t) -- our "endogenous volatility pressure" signal.

Pure numpy/scipy so there is no C++ build step (unlike `tick`). If you want the
battle-tested library instead, swap fit_hawkes/intensity_path for tick.hawkes.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def detect_jumps(ret: np.ndarray, window: int = 63, k: float = 2.5) -> np.ndarray:
    """Boolean mask: a day is an event if |ret| exceeds k * a robust local scale.

    The scale is a rolling median-absolute-deviation (MAD), not a rolling std.
    MAD is robust to the jumps themselves, so a burst of large moves does not
    inflate the threshold and suppress the later (self-excited) events in the
    cluster -- which is exactly what would erase the Hawkes signature.
    """
    s = pd.Series(np.asarray(ret, dtype=float))
    med = s.rolling(window, min_periods=10).median()
    mad = (s - med).abs().rolling(window, min_periods=10).median()
    scale = (1.4826 * mad).bfill().replace(0.0, np.nan).bfill()
    return (s.abs() > k * scale).to_numpy()


def _neg_loglik(params: np.ndarray, t: np.ndarray, T: float) -> float:
    mu, alpha, beta = np.exp(params)           # exp-transform keeps params > 0
    n = t.size
    if n == 0:
        return mu * T
    # recursive excitation state R_i = sum_{j<i} exp(-beta (t_i - t_j))
    R = np.zeros(n)
    for i in range(1, n):
        R[i] = np.exp(-beta * (t[i] - t[i - 1])) * (1.0 + R[i - 1])
    lam = mu + alpha * beta * R
    if np.any(lam <= 0):
        return 1e12
    ll = np.sum(np.log(lam)) - mu * T - alpha * np.sum(1.0 - np.exp(-beta * (T - t)))
    return -ll


def fit_hawkes(event_times: np.ndarray, T: float, n_restarts: int = 12,
               seed: int = 0) -> dict:
    """MLE for lambda(t) = mu + sum alpha*beta*exp(-beta (t - t_i)).

    Uses bounded L-BFGS-B from several starting points and keeps the best
    log-likelihood, which avoids the degenerate alpha->0 optimum that a single
    Nelder-Mead start often falls into.
    """
    t = np.sort(np.asarray(event_times, dtype=float))
    base_rate = max(t.size / T, 1e-3)
    rng = np.random.default_rng(seed)

    # search grid of starting points over (mu, alpha, beta), in log-space
    starts = [np.log([base_rate, a, b])
              for a in (0.2, 0.5, 0.8) for b in (0.05, 0.2, 0.8)]
    starts += [np.log([base_rate * rng.uniform(0.3, 1.5),
                       rng.uniform(0.1, 0.9), rng.uniform(0.03, 1.0)])
               for _ in range(n_restarts)]
    # log-space bounds keep params positive and alpha below ~0.99 (stationary)
    bounds = [(np.log(1e-4), np.log(10)),
              (np.log(1e-3), np.log(0.99)),
              (np.log(1e-3), np.log(5))]

    best = None
    for x0 in starts:
        try:
            res = minimize(_neg_loglik, x0, args=(t, T), method="L-BFGS-B",
                           bounds=bounds)
        except Exception:
            continue
        if best is None or res.fun < best.fun:
            best = res

    mu, alpha, beta = np.exp(best.x)
    return {"mu": float(mu), "alpha": float(alpha), "beta": float(beta),
            "branching_ratio": float(alpha), "loglik": float(-best.fun),
            "n_events": int(t.size), "converged": bool(best.success)}


def intensity_path(event_times: np.ndarray, params: dict, grid: np.ndarray) -> np.ndarray:
    """Conditional intensity evaluated on `grid` (uses only events strictly before)."""
    mu, alpha, beta = params["mu"], params["alpha"], params["beta"]
    t = np.sort(np.asarray(event_times, dtype=float))
    lam = np.full(grid.shape, mu, dtype=float)
    for i, g in enumerate(grid):
        past = t[t < g]
        if past.size:
            lam[i] = mu + alpha * beta * np.exp(-beta * (g - past)).sum()
    return lam


def build_intensity(df: pd.DataFrame, window: int, k: float) -> tuple[np.ndarray, dict, np.ndarray]:
    """End-to-end: detect jumps -> fit -> intensity at end of each day.

    Returns (intensity_per_day, fitted_params, jump_mask).
    """
    jumps = detect_jumps(df["ret"].to_numpy(), window=window, k=k)
    day_index = np.arange(len(df), dtype=float)
    event_times = day_index[jumps]
    T = float(len(df))
    params = fit_hawkes(event_times, T)
    grid = day_index + 0.999                      # evaluate at each day's close
    lam = intensity_path(event_times, params, grid)
    return lam, params, jumps
