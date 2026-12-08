"""Risk-management exit: use the spike-probability as a de-risking signal.

This sidesteps the single-name implied-vol data wall entirely: we don't trade
options, we scale EXPOSURE to an equal-weight basket down when the model says a
cluster of vol spikes is likely. The question is whether that cuts realized vol
and drawdown without giving up too much return -- and whether the contagion
signal does this better than vol level (HAR) alone.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _spike_prob(data: dict, keys: list[str], cut: int, warmup: int = 22) -> np.ndarray:
    """(T,N) out-of-sample spike probability from a logistic on the given features."""
    T, N = data["y"].shape
    tflat = (np.arange(T)[:, None] * np.ones((1, N))).reshape(-1)
    y = data["y"].reshape(-1)
    F = np.stack([data[k] for k in keys], -1).reshape(-1, len(keys))
    fin = np.isfinite(F).all(1) & np.isfinite(y)
    tr = fin & (tflat >= warmup) & (tflat < cut)
    sc = StandardScaler().fit(F[tr])
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(F[tr]), y[tr])
    p = np.full(F.shape[0], np.nan)
    ok = np.isfinite(F).all(1)
    p[ok] = clf.predict_proba(sc.transform(F[ok]))[:, 1]
    return p.reshape(T, N)


def _metrics(r: np.ndarray) -> dict:
    r = r[np.isfinite(r)]
    ann = float(r.mean() * 252); vol = float(r.std() * np.sqrt(252))
    cum = np.cumprod(1 + r); dd = float((cum / np.maximum.accumulate(cum) - 1).min())
    return {"ann_return": round(ann, 3), "ann_vol": round(vol, 3),
            "sharpe": round(ann / (vol + 1e-9), 2), "max_drawdown": round(dd, 3)}


def run(rets: pd.DataFrame, data: dict, cut: int) -> dict:
    T, N = data["y"].shape
    basket = rets.mean(1).to_numpy()                       # equal-weight basket return
    nxt = np.r_[basket[1:], np.nan]                        # next-day return

    def _exposure(pressure):
        tr = pressure[:cut][np.isfinite(pressure[:cut])]
        q50, q90 = np.quantile(tr, 0.5), np.quantile(tr, 0.9)
        e = 1.0 - np.clip((pressure - q50) / (q90 - q50 + 1e-9), 0, 1) * 0.8
        return np.clip(e, 0.2, 1.0)                         # scale 1.0 -> 0.2 as risk rises

    out = {}
    te = slice(cut, T - 1)
    out["buy & hold"] = _metrics(nxt[te])
    for label, keys in {"risk-mgmt (HAR)": ["rv_d", "rv_w", "rv_m"],
                        "risk-mgmt (HAR+contagion)":
                            ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full"]}.items():
        prob = _spike_prob(data, keys, cut)
        pressure = np.nanmean(prob, 1)                      # portfolio spike pressure at t
        expo = _exposure(pressure)
        out[label] = _metrics((expo * nxt)[te])
        out[label]["avg_exposure"] = round(float(np.nanmean(expo[te])), 2)
    return out
