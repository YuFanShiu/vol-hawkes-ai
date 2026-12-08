"""Does an AI-aligned topology beat the baseline graphs for vol-spike warning?

    python run_graphcompare.py --horizon 5

Builds the contagion early-warning on the semiconductor basket with four graphs:
  corr          data-driven correlation-kNN
  industry      real GICS industry blocks
  supply        curated binary supply-chain
  llm           AI-extracted WEIGHTED supply-chain (confidence per edge)
and reports each graph's +contagion OOS ROC-AUC/PR-AUC/lift plus a paired
bootstrap of the AUC gain over HAR, and llm vs the baselines head-to-head.
"""
from __future__ import annotations
import os, argparse
import numpy as np
from sklearn.metrics import roc_auc_score
from src import universe as u, mvhawkes as mv, earlywarn as ew

CACHE = os.path.join(os.path.dirname(__file__), "data", "semi_prices.csv")
IND = os.path.join(os.path.dirname(__file__), "data", "industries.csv")


def _boot(y, pa, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = len(y); d = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, m, m); yb = y[idx]
        if yb.min() == yb.max():
            d[b] = 0.0; continue
        d[b] = roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])
    return (round(float(d.mean()), 4),
            (round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)),
            round(float((d <= 0).mean()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--jump-k", type=float, default=2.5)
    ap.add_argument("--train-frac", type=float, default=0.6)
    args = ap.parse_args()

    px = u.load_prices(u.SEMI, cache=CACHE)
    rets = u.returns(px)
    T = len(rets); cut = int(T * args.train_frac); names = list(rets.columns)
    events = u.jump_events(rets, window=63, k=args.jump_k)

    print(f"\n=== graph comparison for vol-spike early warning (next {args.horizon}d) ===\n")
    graphs = ["corr", "industry", "industry_corr", "supply", "llm"]
    con_pred = {}; har_pred = None; y_te = None
    print(f"{'graph':<16}{'edges':>7}{'contagion-AUC':>15}{'PR-AUC':>8}{'lift':>7}{'dAUC vs HAR':>13}{'p':>7}")
    for g in graphs:
        W = u.build_graph(g, rets, cut, names, industries_csv=IND)
        params = mv.fit([e[e < cut] for e in events], W, float(cut))
        data = ew.build(rets, events, W, params, horizon=args.horizon)
        res = ew.run(data, args.train_frac)
        y_te = res["y_te"]
        con_pred[g] = res["preds"]["HAR+contagion"][1]
        har_pred = res["preds"]["HAR"][1]
        m = res["metrics"]["HAR+contagion"]
        dauc, ci, p = _boot(y_te, con_pred[g], har_pred)
        print(f"{g:<16}{int((W>0).sum()):>7}{m['roc_auc']:>15.3f}{m['pr_auc']:>8.3f}"
              f"{m['lift']:>7.2f}{dauc:>+13.4f}{p:>7.3f}")

    print("\n--- head-to-head (paired bootstrap, ROC-AUC): llm topology vs baselines ---")
    for base in ["corr", "supply", "industry"]:
        dauc, ci, p = _boot(y_te, con_pred["llm"], con_pred[base])
        print(f"  llm vs {base:<10} dAUC={dauc:+.4f}  95%CI={ci}  p={p}")


if __name__ == "__main__":
    main()
