"""Cross-sectional vol-spike EARLY WARNING.

Task: at the end of day t, for each stock, predict whether it will have a
volatility spike (a detected jump) within the next H trading days. This is the
native home of the three signals:
  - Hawkes self-intensity  = the conditional probability of the stock's own next jump
  - sector contagion       = extra jump pressure from peers that just spiked
  - (AI news, pluggable)   = text-driven idiosyncratic events

No traded premium is needed, so none of the single-name-implied-vol data wall
applies. Baseline to beat = HAR vol features. Scored out-of-sample by ROC-AUC,
PR-AUC, precision@top-decile, lift, and warning lead-time.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from . import mvhawkes as mv


def build(rets: pd.DataFrame, events, W, params, horizon: int = 5,
          rv_window: int = 5, news_panel: pd.DataFrame | None = None,
          earnings_df: pd.DataFrame | None = None,
          marks: list | None = None) -> dict:
    T, N = len(rets), rets.shape[1]
    grid = np.arange(T, dtype=float) + 0.999
    lam_full = mv.node_intensities(events, W, params, grid)
    lam_self = mv.node_intensities(events, W, {**params, "a_nbr": 0.0}, grid)

    jump = np.zeros((T, N))
    for i, ev in enumerate(events):
        idx = ev.astype(int)
        jump[idx[idx < T], i] = 1.0

    # label: any jump in (t, t+H]
    y = np.full((T, N), np.nan)
    for t in range(T - 1):
        hi = min(t + 1 + horizon, T)
        y[t] = (jump[t + 1:hi].sum(0) > 0).astype(float)

    rv_d = np.zeros((T, N)); rv_w = np.zeros((T, N)); rv_m = np.zeros((T, N))
    for i, c in enumerate(rets.columns):
        v = pd.Series(rets[c].to_numpy()).pow(2).rolling(rv_window, min_periods=1).mean().pow(0.5)
        rv_d[:, i] = v
        rv_w[:, i] = v.rolling(5, min_periods=1).mean().to_numpy()
        rv_m[:, i] = v.rolling(22, min_periods=1).mean().to_numpy()
    out = {"y": y, "jump": jump, "rv_d": rv_d, "rv_w": rv_w, "rv_m": rv_m,
           "lam_self": lam_self, "lam_full": lam_full, "dates": rets.index,
           "horizon": horizon}

    # marked (jump-size-weighted) intensities, if marks supplied
    if marks is not None:
        out["lam_self_m"] = mv.node_intensities(events, W, {**params, "a_nbr": 0.0},
                                                grid, marks=marks)
        out["lam_full_m"] = mv.node_intensities(events, W, params, grid, marks=marks)

    # scheduled-earnings calendar baseline: earn_next[t,i] = 1 if a known earnings
    # date falls in (t, t+H]. This is exactly what an earnings calendar "predicts".
    if earnings_df is not None:
        cal = rets.index
        earn_next = np.zeros((T, N))
        col = {c: i for i, c in enumerate(rets.columns)}
        for s, grp in earnings_df.groupby("symbol"):
            if s not in col:
                continue
            i = col[s]
            for d in pd.to_datetime(grp["earnings_date"]):
                e = cal.searchsorted(d)                       # first trading day >= earnings
                lo = max(e - horizon, 0)
                earn_next[lo:e, i] = 1.0                       # days from which it's in-window
        out["earn"] = earn_next
    return out

    # optional AI news feature: a decayed daily sentiment per name, aligned to the
    # price panel (0 where no news). news_panel: index=date, columns=tickers.
    if news_panel is not None:
        news = np.zeros((T, N))
        np_ = news_panel.reindex(rets.index)
        for i, c in enumerate(rets.columns):
            if c in np_.columns:
                s = np_[c].astype(float)
                # 5-day EWMA of sentiment so a headline's signal persists a few days
                news[:, i] = s.ewm(span=5, min_periods=1).mean().fillna(0.0).to_numpy()
        out["news"] = news
        out["news_cover"] = float((news != 0).any(0).mean())   # frac of names with news
    return out


def _metrics(y, p, topfrac=0.10):
    base = float(y.mean())
    k = max(int(len(p) * topfrac), 1)
    top = np.argsort(p)[-k:]
    prec_at = float(y[top].mean())
    return {"roc_auc": round(float(roc_auc_score(y, p)), 3),
            "pr_auc": round(float(average_precision_score(y, p)), 3),
            "prec@10%": round(prec_at, 3),
            "lift": round(prec_at / base, 2) if base > 0 else 0.0,
            "base_rate": round(base, 3)}


def run(data: dict, train_frac: float = 0.6, warmup: int = 22,
        extra_tiers: dict | None = None) -> dict:
    T, N = data["y"].shape
    cut = int(T * train_frac)
    tflat = (np.arange(T)[:, None] * np.ones((1, N))).reshape(-1)

    tiers = {
        "HAR": ["rv_d", "rv_w", "rv_m"],
        "HAR+selfHawkes": ["rv_d", "rv_w", "rv_m", "lam_self"],
        "HAR+contagion": ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full"],
    }
    if extra_tiers:
        tiers.update(extra_tiers)

    y = data["y"].reshape(-1)
    # common valid mask across ALL features used (so test rows are aligned/paired)
    allkeys = sorted({k for ks in tiers.values() for k in ks})
    Fall = np.stack([data[k] for k in allkeys], axis=-1).reshape(-1, len(allkeys))
    fin = np.isfinite(Fall).all(1) & np.isfinite(y)
    tr = fin & (tflat >= warmup) & (tflat < cut)
    te = fin & (tflat >= cut)

    name_idx = (np.ones((T, 1)) * np.arange(N)[None, :]).reshape(-1).astype(int)
    out = {"metrics": {}, "preds": {}, "cut": cut, "y_te": y[te],
           "name_idx_te": name_idx[te]}
    for label, keys in tiers.items():
        F = np.stack([data[k] for k in keys], axis=-1).reshape(-1, len(keys))
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(F[tr]), y[tr])
        p_te = clf.predict_proba(sc.transform(F[te]))[:, 1]
        out["metrics"][label] = _metrics(y[te], p_te)
        out["preds"][label] = (y[te], p_te)      # same y[te] across tiers now
    return out


def bootstrap_auc_diff(out: dict, ref: str, alt: str, n: int = 2000,
                       seed: int = 0) -> dict:
    """Paired bootstrap of the OOS ROC-AUC difference (alt - ref)."""
    y = out["y_te"]
    p_ref = out["preds"][ref][1]
    p_alt = out["preds"][alt][1]
    rng = np.random.default_rng(seed)
    m = len(y)
    diffs = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, m, m)
        yb = y[idx]
        if yb.min() == yb.max():
            diffs[b] = 0.0; continue
        diffs[b] = roc_auc_score(yb, p_alt[idx]) - roc_auc_score(yb, p_ref[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta_auc": round(float(diffs.mean()), 4),
            "ci95": (round(float(lo), 4), round(float(hi), 4)),
            "p_value": round(float((diffs <= 0).mean()), 4),
            "ref": ref, "alt": alt}


def walk_forward(data: dict, tiers: dict, n_splits: int = 5, warmup: int = 22,
                 init_frac: float = 0.4) -> dict:
    """Expanding-window walk-forward: AUC per out-of-sample block for each tier."""
    T, N = data["y"].shape
    tflat = (np.arange(T)[:, None] * np.ones((1, N))).reshape(-1)
    y = data["y"].reshape(-1)
    starts = np.linspace(int(T * init_frac), T, n_splits + 1).astype(int)
    res = {label: [] for label in tiers}
    for k in range(n_splits):
        c0, c1 = starts[k], starts[k + 1]
        for label, keys in tiers.items():
            F = np.stack([data[q] for q in keys], -1).reshape(-1, len(keys))
            fin = np.isfinite(F).all(1) & np.isfinite(y)
            tr = fin & (tflat >= warmup) & (tflat < c0)
            te = fin & (tflat >= c0) & (tflat < c1)
            if te.sum() < 50 or y[te].min() == y[te].max() or tr.sum() < 100:
                res[label].append(np.nan); continue
            sc = StandardScaler().fit(F[tr])
            clf = LogisticRegression(max_iter=1000).fit(sc.transform(F[tr]), y[tr])
            p = clf.predict_proba(sc.transform(F[te]))[:, 1]
            res[label].append(float(roc_auc_score(y[te], p)))
    return res


def peer_conditional(data: dict, lookback: int = 3) -> dict:
    """Is a stock more likely to spike right after a PEER spiked? (contagion sanity)"""
    T, N = data["jump"].shape
    jump = data["jump"]
    # peer_recent[t,i] = any peer jumped in last `lookback` days (uses graph? use any-other-name)
    peer_recent = np.zeros((T, N))
    roll = pd.DataFrame(jump).rolling(lookback, min_periods=1).sum().to_numpy()
    total = roll.sum(1, keepdims=True)
    for i in range(N):
        peer_recent[:, i] = (total[:, 0] - roll[:, i]) > 0        # some OTHER name jumped
    y = data["y"]
    fin = np.isfinite(y)
    cond = peer_recent.astype(bool) & fin
    uncond = (~peer_recent.astype(bool)) & fin
    return {"spike_rate_after_peer": round(float(y[cond].mean()), 3),
            "spike_rate_no_peer": round(float(y[uncond].mean()), 3),
            "lookback": lookback}
