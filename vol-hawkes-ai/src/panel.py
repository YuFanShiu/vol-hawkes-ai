"""Pooled panel forecast + backtest across a sector basket.

For every name we build HAR features plus two Hawkes signals from the graph fit:
  lam_self  = node intensity with contagion switched off (own jumps only)
  lam_full  = node intensity with sector contagion on (own + peers)
The incremental value of lam_full over lam_self is the *sector-contagion* signal.
All names are stacked into one panel and split by time (out-of-sample).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import mvhawkes as mv


def _qlike(y, f):
    y2, f2 = y ** 2, np.clip(f ** 2, 1e-12, None)
    return float(np.mean(y2 / f2 - np.log(y2 / f2) - 1.0))


def build_panel(rets: pd.DataFrame, events, W, params, vix: pd.Series | None,
                rv_window: int = 5) -> pd.DataFrame:
    grid = np.arange(len(rets), dtype=float) + 0.999
    lam_full = mv.node_intensities(events, W, params, grid)
    lam_self = mv.node_intensities(events, W, {**params, "a_nbr": 0.0}, grid)

    vix_arr = None
    if vix is not None:
        v = vix.reindex(rets.index).ffill().bfill().to_numpy() / 100.0

    rows = []
    for i, name in enumerate(rets.columns):
        r = rets[name].to_numpy()
        rv = pd.Series(r).pow(2).rolling(rv_window, min_periods=1).mean().pow(0.5)
        d = pd.DataFrame({
            "tday": np.arange(len(rets)),
            "name": name,
            "rv_d": rv,
            "rv_w": rv.rolling(5, min_periods=1).mean(),
            "rv_m": rv.rolling(22, min_periods=1).mean(),
            "lam_self": lam_self[:, i],
            "lam_full": lam_full[:, i],
            "y": rv.shift(-1),
        })
        if vix is not None:
            d["vix"] = v
        rows.append(d)
    panel = pd.concat(rows, ignore_index=True)
    need = ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full", "y"]
    return panel.dropna(subset=need).reset_index(drop=True)


def forecast(panel: pd.DataFrame, train_frac: float = 0.6) -> dict:
    days = np.sort(panel["tday"].unique())
    cut_day = days[int(len(days) * train_frac)]
    tr, te = panel["tday"] < cut_day, panel["tday"] >= cut_day

    tiers = {
        "HAR": ["rv_d", "rv_w", "rv_m"],
        "HAR+selfHawkes": ["rv_d", "rv_w", "rv_m", "lam_self"],
        "HAR+sectorContagion": ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full"],
    }
    if "vix" in panel:
        tiers["HAR+contagion+VIX"] = ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full", "vix"]

    y = panel["y"].to_numpy()
    floor = max(1e-5, 0.05 * np.median(np.abs(y[tr])))
    out, preds = {}, {}
    for name, cols in tiers.items():
        X = panel[cols].to_numpy()
        m = Ridge(alpha=1.0).fit(X[tr], y[tr])
        p = np.clip(m.predict(X), floor, None)
        preds[name] = p
        out[name] = {"rmse": float(np.sqrt(np.mean((p[te] - y[te]) ** 2))),
                     "qlike": _qlike(y[te], p[te])}
    return {"metrics": out, "preds": preds, "test_mask": te.to_numpy(),
            "cut_day": cut_day}


def backtest(panel: pd.DataFrame, fc: dict, cost_k: float = 1.0) -> dict:
    te = fc["test_mask"]
    sub = panel[te].reset_index(drop=True)
    realized = sub["y"].to_numpy()
    premium = cost_k * sub["rv_d"].to_numpy()
    payoff = realized - premium

    def _stats(inmkt):
        pnl = np.where(inmkt, payoff, 0.0)
        act = pnl[inmkt]
        n = int(inmkt.sum())
        return {"pnl_per_trade": round(float(act.mean()) if n else 0.0, 5),
                "trades": n, "hit": round(float((act > 0).mean()) if n else 0.0, 3),
                "sharpe": round(float(act.mean() / (act.std() + 1e-12) * np.sqrt(252)) if n else 0.0, 2)}

    res = {}
    for name, p in fc["preds"].items():
        res[name] = _stats(p[te] > premium)
    # pure sector-contagion trigger: long vol when contagion intensity is high
    lam = sub["lam_full"].to_numpy()
    res["Contagion spike (top tercile)"] = _stats(lam > np.quantile(lam, 0.66))
    res["Always long vol"] = _stats(np.ones(len(sub), bool))
    return res
