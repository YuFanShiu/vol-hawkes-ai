"""Three directions + multi-sample validation, in one report.

    python run_directions.py --horizon 5

(1) factor-residualized contagion   -- real lead-lag vs common factor
(3) directed + marked Hawkes         -- does supply-chain direction / jump-size help
(5) risk-management exit             -- de-risk on spike pressure (no implied vol needed)
(+) walk-forward                     -- is the contagion AUC gain stable across time
"""
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd
from src import universe as u, mvhawkes as mv, earlywarn as ew, factors, riskmgmt

CACHE = os.path.join(os.path.dirname(__file__), "data", "semi_prices.csv")
IND = os.path.join(os.path.dirname(__file__), "data", "industries.csv")


def _fit(rets, graph, jump_k, train_frac):
    T = len(rets); cut = int(T * train_frac); names = list(rets.columns)
    W = u.build_graph(graph, rets, cut, names, industries_csv=IND)
    events, marks = u.jump_marks(rets, window=63, k=jump_k)
    params = mv.fit([e[e < cut] for e in events], W, float(cut))
    return W, events, marks, params, cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--jump-k", type=float, default=2.5)
    ap.add_argument("--train-frac", type=float, default=0.6)
    args = ap.parse_args()
    px = u.load_prices(u.SEMI, cache=CACHE)
    rets = u.returns(px)

    # ---------- (1) factor-residualized contagion ----------
    print(f"\n=== (1) factor-residualized contagion (next {args.horizon}d) ===")
    resid = factors.residualize(rets, n_factors=1)
    for label, rr in {"raw returns": rets, "residual (common factor removed)": resid}.items():
        W, ev, mk, pr, cut = _fit(rr, "llm", args.jump_k, args.train_frac)
        data = ew.build(rr, ev, W, pr, horizon=args.horizon)
        res = ew.run(data, args.train_frac)
        b = ew.bootstrap_auc_diff(res, "HAR", "HAR+contagion")
        m = res["metrics"]
        print(f"  [{label}] HAR {m['HAR']['roc_auc']:.3f} -> +contagion "
              f"{m['HAR+contagion']['roc_auc']:.3f}  dAUC={b['delta_auc']:+.4f} p={b['p_value']}")

    # ---------- (3) directed + marked Hawkes ----------
    print(f"\n=== (3) directed + marked Hawkes ===")
    W, ev, mk, pr, cut = _fit(rets, "llm", args.jump_k, args.train_frac)
    Wd = u.build_graph("llm_dir", rets, cut, list(rets.columns), industries_csv=IND)
    base = ew.build(rets, ev, W, pr, horizon=args.horizon, marks=mk)
    prd = mv.fit([e[e < cut] for e in ev], Wd, float(cut))
    dird = ew.build(rets, ev, Wd, prd, horizon=args.horizon, marks=mk)
    rb = ew.run(base, args.train_frac,
                extra_tiers={"HAR+contagion+marked":
                             ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full", "lam_self_m", "lam_full_m"]})
    rd = ew.run(dird, args.train_frac)
    print(f"  undirected contagion     : {rb['metrics']['HAR+contagion']['roc_auc']:.3f}")
    print(f"  + marked (jump size)      : {rb['metrics']['HAR+contagion+marked']['roc_auc']:.3f}")
    print(f"  directed supply-chain     : {rd['metrics']['HAR+contagion']['roc_auc']:.3f}")
    bd = ew.bootstrap_auc_diff(
        {"y_te": rb["y_te"], "preds": {"u": rb["preds"]["HAR+contagion"],
                                       "m": rb["preds"]["HAR+contagion+marked"]}}, "u", "m")
    print(f"  marked vs undirected: dAUC={bd['delta_auc']:+.4f} 95%CI={bd['ci95']} p={bd['p_value']}")

    # ---------- (5) risk-management exit ----------
    print(f"\n=== (5) risk-management exit (de-risk on spike pressure) ===")
    rm = riskmgmt.run(rets, base, cut)
    print(f"  {'strategy':<28}{'annRet':>8}{'annVol':>8}{'Sharpe':>8}{'maxDD':>8}{'expo':>7}")
    for label, m in rm.items():
        print(f"  {label:<28}{m['ann_return']:>8.2f}{m['ann_vol']:>8.2f}{m['sharpe']:>8.2f}"
              f"{m['max_drawdown']:>8.2f}{m.get('avg_exposure', 1.0):>7.2f}")

    # ---------- (+) walk-forward ----------
    print(f"\n=== (+) walk-forward (5 expanding splits) ===")
    wf = ew.walk_forward(base, {"HAR": ["rv_d", "rv_w", "rv_m"],
                                "HAR+contagion": ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full"]})
    for label, aucs in wf.items():
        a = np.array(aucs)
        print(f"  {label:<16} AUC per split {[round(x,3) for x in aucs]}  mean={np.nanmean(a):.3f}±{np.nanstd(a):.3f}")
    gain = np.array(wf["HAR+contagion"]) - np.array(wf["HAR"])
    print(f"  contagion gain per split: {[round(x,3) for x in gain]}  "
          f"(positive in {int((gain>0).sum())}/{len(gain)})\n")


if __name__ == "__main__":
    main()
