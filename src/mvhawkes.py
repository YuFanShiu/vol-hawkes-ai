"""Graph-structured multivariate Hawkes ("topological Hawkes, lite").

Node i's intensity gets self-excitation plus contagion from its graph neighbours
only (excitation flows along the sparse industry graph, O(|E|) not O(D^2)):

    lambda_i(t) = mu_i + a_self * S_i(t) + a_nbr * sum_j W[i,j] * S_j(t)
    S_j(t)      = sum_{t^j_m < t} beta * exp(-beta (t - t^j_m))

W is the row-normalised peer adjacency (universe.peer_graph). Parameters:
per-node baselines mu_i, a shared self-excitation a_self, a shared contagion
strength a_nbr, and one decay beta. a_self + a_nbr < 1 => (roughly) stationary.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def _kernel_sum(query: np.ndarray, source: np.ndarray, beta: float,
                weights: np.ndarray | None = None) -> np.ndarray:
    """For each q in `query`: sum over s in `source` with s<q of
    w_s * beta*exp(-beta(q-s)). weights (per source event) default to 1 (unmarked)."""
    if query.size == 0 or source.size == 0:
        return np.zeros(query.size)
    d = query[:, None] - source[None, :]
    out = np.zeros_like(d)
    m = d > 0
    out[m] = beta * np.exp(-beta * d[m])       # compute only where valid (no overflow)
    if weights is not None:
        out = out * weights[None, :]
    return out.sum(1)


def _neg_ll(logp: np.ndarray, events: list[np.ndarray], W: np.ndarray, T: float) -> float:
    D = len(events)
    mu = np.exp(logp[:D])
    a_self, a_nbr, beta = np.exp(logp[D:D + 3])
    G = np.array([np.sum(1.0 - np.exp(-beta * (T - ev))) if ev.size else 0.0
                  for ev in events])
    ll = 0.0
    for i in range(D):
        integral = mu[i] * T + a_self * G[i] + a_nbr * float(W[i] @ G)
        ev_i = events[i]
        if ev_i.size == 0:
            ll -= integral
            continue
        lam = mu[i] + a_self * _kernel_sum(ev_i, ev_i, beta)
        for j in np.nonzero(W[i])[0]:
            lam = lam + a_nbr * W[i, j] * _kernel_sum(ev_i, events[j], beta)
        if np.any(lam <= 0):
            return 1e12
        ll += np.sum(np.log(lam)) - integral
    return -ll


def fit(events: list[np.ndarray], W: np.ndarray, T: float,
        n_restarts: int = 4, seed: int = 0) -> dict:
    D = len(events)
    rates = np.array([max(ev.size / T, 1e-3) for ev in events])
    rng = np.random.default_rng(seed)
    bounds = ([(np.log(1e-4), np.log(5))] * D +
              [(np.log(1e-3), np.log(0.9)),      # a_self
               (np.log(1e-3), np.log(0.9)),      # a_nbr
               (np.log(0.02), np.log(3))])       # beta
    starts = [np.log(np.r_[rates, [a_s, a_n, b]])
              for a_s in (0.2, 0.4) for a_n in (0.2, 0.4) for b in (0.1,)]
    starts += [np.log(np.r_[rates * rng.uniform(0.5, 1.5, D),
                            [rng.uniform(0.1, 0.5), rng.uniform(0.1, 0.5),
                             rng.uniform(0.05, 0.4)]]) for _ in range(n_restarts)]
    best = None
    for x0 in starts:
        res = minimize(_neg_ll, x0, args=(events, W, T), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    mu = np.exp(best.x[:D])
    a_self, a_nbr, beta = np.exp(best.x[D:D + 3])
    return {"mu": mu, "a_self": float(a_self), "a_nbr": float(a_nbr),
            "beta": float(beta), "loglik": float(-best.fun),
            "branching_total": float(a_self + a_nbr),
            "contagion_share": float(a_nbr / (a_self + a_nbr + 1e-12))}


def node_intensities(events: list[np.ndarray], W: np.ndarray, params: dict,
                     grid: np.ndarray, marks: list[np.ndarray] | None = None) -> np.ndarray:
    """(len(grid), D) matrix of lambda_i evaluated at each grid time.

    If `marks` is given (per-event weights, e.g. jump size), the excitation is
    magnitude-weighted (a "marked" Hawkes intensity).
    """
    D = len(events)
    mu, a_self, a_nbr, beta = params["mu"], params["a_self"], params["a_nbr"], params["beta"]
    cols = []
    for j, ev in enumerate(events):
        w = None if marks is None else marks[j]
        cols.append(_kernel_sum(grid, ev, beta, weights=w))
    S = np.column_stack(cols)                                             # (G, D)
    lam = mu[None, :] + a_self * S + a_nbr * (S @ W.T)                     # contagion via W
    return lam


# --------------------------------------------------------------------------- #
#  Discrete-day simulator (for validation only)
# --------------------------------------------------------------------------- #
def simulate(n_days: int, W: np.ndarray, mu: np.ndarray,
             a_self: float, a_nbr: float, beta: float,
             seed: int = 0) -> list[np.ndarray]:
    D = W.shape[0]
    rng = np.random.default_rng(seed)
    S = np.zeros(D)
    ev = [[] for _ in range(D)]
    decay = np.exp(-beta)
    for t in range(n_days):
        lam = mu + a_self * S + a_nbr * (W @ S)
        fire = rng.uniform(size=D) < (1.0 - np.exp(-np.clip(lam, 0, None)))
        S = S * decay
        S[fire] += beta
        for i in np.nonzero(fire)[0]:
            ev[i].append(float(t))
    return [np.array(e) for e in ev]
