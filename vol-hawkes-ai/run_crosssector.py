"""Cross-sector replication + significance test of the early-warning result.

    python run_crosssector.py --horizon 5

Runs the vol-spike early-warning on semis, banks and energy (correlation peer
graph, which is sector-agnostic), and for each reports HAR vs +selfHawkes vs
+contagion, the peer-conditional spike rate, and a paired bootstrap 95% CI /
p-value for the contagion ROC-AUC gain over HAR.
"""
from __future__ import annotations
import os, argparse
import pandas as pd
from src import universe as u, mvhawkes as mv, earlywarn as ew

CACHE_DIR = os.path.join(os.path.dirname(__file__), "data")


def _prices(name, tickers):
    stem = "semi" if name == "semis" else name          # reuse the shared semi cache
    cache = os.path.join(CACHE_DIR, f"{stem}_prices.csv")
    return u.load_prices(tickers, start="2018-01-01", end="2024-07-01", cache=cache)


def run_sector(name, tickers, horizon, train_frac=0.6, jump_k=2.5):
    px = _prices(name, tickers)
    px = px.dropna(axis=1, how="all")                     # drop failed/delisted tickers
    rets = u.returns(px).dropna(how="any")
    T = len(rets); cut = int(T * train_frac); names = list(rets.columns)
    W = u.build_graph("corr", rets, cut, names)           # sector-agnostic graph
    events = u.jump_events(rets, window=63, k=jump_k)
    params = mv.fit([e[e < cut] for e in events], W, float(cut))
    data = ew.build(rets, events, W, params, horizon=horizon)
    res = ew.run(data, train_frac)
    pc = ew.peer_conditional(data)
    boot = ew.bootstrap_auc_diff(res, "HAR", "HAR+contagion")
    return res, pc, boot, len(names), T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--sectors", nargs="*", default=["semis", "banks", "energy"])
    args = ap.parse_args()

    print(f"\n=== cross-sector vol-spike early warning (next {args.horizon}d) ===\n")
    for name in args.sectors:
        tickers = u.SECTORS[name]
        try:
            res, pc, boot, nn, T = run_sector(name, tickers, args.horizon)
        except Exception as e:
            print(f"[{name}] failed: {e}\n"); continue
        m = res["metrics"]
        print(f"### {name.upper()}  ({nn} names, {T} days)")
        print(f"  peer-conditional spike rate: {pc['spike_rate_after_peer']} "
              f"(after peer) vs {pc['spike_rate_no_peer']} (no peer)")
        print(f"  {'model':<16}{'ROC-AUC':>9}{'PR-AUC':>8}{'lift':>7}")
        for label in m:
            print(f"  {label:<16}{m[label]['roc_auc']:>9.3f}{m[label]['pr_auc']:>8.3f}{m[label]['lift']:>7.2f}")
        print(f"  contagion vs HAR  dAUC={boot['delta_auc']:+.4f}  "
              f"95%CI={boot['ci95']}  p={boot['p_value']}\n")


if __name__ == "__main__":
    main()
