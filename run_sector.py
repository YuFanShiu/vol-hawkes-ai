"""Sector-level driver: individual stocks + topological (graph) Hawkes + backtest.

    python run_sector.py                 # uses cached semi_prices.csv if present
    python run_sector.py --start 2018-01-01 --end 2024-07-01 --jump-k 2.5

Fits a graph-structured multivariate Hawkes over a semiconductor basket, splits
each stock's endogenous jump pressure into self vs sector-contagion, and tests
whether the contagion signal improves realized-vol forecasting and a pooled
long-straddle backtest.
"""
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import universe as u, mvhawkes as mv, panel as P

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)
PRICE_CACHE = os.path.join(os.path.dirname(__file__), "data", "semi_prices.csv")
VIX_CACHE = os.path.join(os.path.dirname(__file__), "data", "vix.csv")


def _vix(index, start, end):
    if os.path.exists(VIX_CACHE):
        s = pd.read_csv(VIX_CACHE, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        import yfinance as yf
        s = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s.to_csv(VIX_CACHE)
    s.index = pd.to_datetime(s.index)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2024-07-01")
    ap.add_argument("--jump-k", type=float, default=2.5)
    ap.add_argument("--k-neighbors", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--graph", default="corr",
                    choices=["corr", "industry", "industry_corr", "supply", "llm"],
                    help="topology: correlation-kNN, real GICS industry block, their intersection, or curated supply-chain")
    args = ap.parse_args()

    print("\n=== sector: individual stocks + topological Hawkes ===\n")
    px = u.load_prices(u.SEMI, start=args.start, end=args.end, cache=PRICE_CACHE)
    rets = u.returns(px)
    n = len(rets)
    cut = int(n * args.train_frac)
    print(f"{px.shape[1]} names, {n} days ({rets.index.min().date()} -> {rets.index.max().date()})")

    names = list(rets.columns)
    IND = os.path.join(os.path.dirname(__file__), "data", "industries.csv")
    W = u.build_graph(args.graph, rets, cut, names, industries_csv=IND, k=args.k_neighbors)
    events = u.jump_events(rets, window=63, k=args.jump_k)
    tot = int(sum(len(e) for e in events))
    print(f"graph={args.graph} | edges: {int((W>0).sum())} | jump events: {tot} "
          f"({tot/px.shape[1]:.0f}/name)")

    fit = mv.fit(events, W, float(n))
    print(f"\nGraph Hawkes:  a_self={fit['a_self']:.3f}  a_nbr={fit['a_nbr']:.3f}  "
          f"beta={fit['beta']:.3f}")
    print(f"  total branching={fit['branching_total']:.3f}  "
          f"sector-contagion share={100*fit['contagion_share']:.0f}%")

    try:
        vix = _vix(rets.index, args.start, args.end)
    except Exception as e:
        print("  (VIX unavailable:", e, ")"); vix = None

    panel = P.build_panel(rets, events, W, fit, vix)
    fc = P.forecast(panel, args.train_frac)
    print("\n--- Realized-vol forecast (pooled, out-of-sample) ---")
    print(f"{'model':<24}{'RMSE':>10}{'QLIKE':>10}")
    for name, m in fc["metrics"].items():
        print(f"{name:<24}{m['rmse']:>10.5f}{m['qlike']:>10.4f}")

    bt = P.backtest(panel, fc)
    print("\n--- Pooled long-straddle backtest (out-of-sample) ---")
    print(f"{'signal':<32}{'pnl/trade':>10}{'trades':>8}{'hit':>7}{'Sharpe':>8}")
    for name, r in bt.items():
        print(f"{name:<32}{r['pnl_per_trade']:>10.5f}{r['trades']:>8}{r['hit']:>7.2f}{r['sharpe']:>8.2f}")

    _plots(rets, events, W, fit, names)
    print(f"\nPlots written to {OUT}/\n")


def _plots(rets, events, W, fit, names):
    import numpy as np
    # sector contagion heatmap (row-normalised peer weights)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(W, cmap="magma")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_title("Sector peer graph W (row = excited, col = exciter)")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    fig.savefig(f"{OUT}/sector_01_graph.png", dpi=130); plt.close(fig)

    # aggregate sector contagion intensity over time
    grid = np.arange(len(rets), dtype=float) + 0.999
    lam_full = mv.node_intensities(events, W, fit, grid)
    lam_self = mv.node_intensities(events, W, {**fit, "a_nbr": 0.0}, grid)
    contagion = (lam_full - lam_self).mean(1)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(rets.index, lam_full.mean(1), lw=0.9, label="total intensity")
    ax.plot(rets.index, contagion, lw=0.9, label="sector-contagion component")
    ax.set_title("Basket-average Hawkes intensity: total vs sector-contagion")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(f"{OUT}/sector_02_contagion.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
