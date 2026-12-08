"""Earnings-controlled early warning: does the model beat an earnings CALENDAR?

    python run_earnctrl.py --graph llm --horizon 5

The toughest, most honest test of the critique "an earnings calendar could predict
these spikes too". We add the scheduled-earnings calendar as a baseline feature and
ask: (1) does Hawkes+contagion add predictive AUC ON TOP of the calendar, and
(2) does the model still predict NON-earnings (unscheduled) spikes?
"""
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src import universe as u, mvhawkes as mv, earlywarn as ew

CACHE = os.path.join(os.path.dirname(__file__), "data", "semi_prices.csv")
IND = os.path.join(os.path.dirname(__file__), "data", "industries.csv")
EARN = os.path.join(os.path.dirname(__file__), "data", "earnings_dates_semis.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="llm")
    ap.add_argument("--jump-k", type=float, default=2.5)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.6)
    args = ap.parse_args()

    print(f"\n=== earnings-controlled early warning (next {args.horizon}d) ===\n")
    px = u.load_prices(u.SEMI, cache=CACHE)
    rets = u.returns(px)
    T = len(rets); cut = int(T * args.train_frac); names = list(rets.columns)
    W = u.build_graph(args.graph, rets, cut, names, industries_csv=IND)
    events = u.jump_events(rets, window=63, k=args.jump_k)
    params = mv.fit([e[e < cut] for e in events], W, float(cut))
    earn = pd.read_csv(EARN)
    data = ew.build(rets, events, W, params, horizon=args.horizon, earnings_df=earn)

    tiers = {
        "earnings-calendar": ["earn"],
        "HAR": ["rv_d", "rv_w", "rv_m"],
        "HAR+earnings": ["rv_d", "rv_w", "rv_m", "earn"],
        "HAR+earn+selfHawkes": ["rv_d", "rv_w", "rv_m", "earn", "lam_self"],
        "HAR+earn+contagion": ["rv_d", "rv_w", "rv_m", "earn", "lam_self", "lam_full"],
    }
    res = ew.run(data, args.train_frac, extra_tiers={k: v for k, v in tiers.items()
                                                     if k not in ("HAR",)})
    base = res["metrics"]["HAR"]["base_rate"]
    print(f"--- out-of-sample (base rate {base}) ---")
    print(f"{'model':<22}{'ROC-AUC':>9}{'PR-AUC':>8}{'lift':>7}")
    for label in tiers:
        m = res["metrics"][label]
        print(f"{label:<22}{m['roc_auc']:>9.3f}{m['pr_auc']:>8.3f}{m['lift']:>7.2f}")

    print("\n--- key test: does the network add OVER the earnings calendar? ---")
    b = ew.bootstrap_auc_diff(res, "HAR+earnings", "HAR+earn+contagion")
    print(f"  contagion vs (HAR+earnings):  dAUC={b['delta_auc']:+.4f} "
          f"95%CI={b['ci95']}  p={b['p_value']}")

    # (2) predict NON-earnings spikes: restrict test to rows OUTSIDE earnings windows
    earn_flat = data["earn"].reshape(-1)
    te_idx = np.where((np.arange(T)[:, None] * np.ones((1, len(names)))).reshape(-1) >= cut)[0]
    # align: res preds are over the common test mask; rebuild that mask the same way
    print("\n--- can it predict NON-earnings (unscheduled) spikes? ---")
    y = res["y_te"]
    # recover earn flag for the exact test rows via name_idx + recompute is complex;
    # instead evaluate on test rows where earn==0 using a fresh aligned computation:
    _non_earn_eval(data, cut, T, names, args.train_frac)


def _non_earn_eval(data, cut, T, names, train_frac):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    tflat = (np.arange(T)[:, None] * np.ones((1, len(names)))).reshape(-1)
    y = data["y"].reshape(-1)
    earn = data["earn"].reshape(-1)
    for label, keys in {"HAR": ["rv_d", "rv_w", "rv_m"],
                        "HAR+contagion": ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full"]}.items():
        F = np.stack([data[k] for k in keys], -1).reshape(-1, len(keys))
        fin = np.isfinite(F).all(1) & np.isfinite(y)
        tr = fin & (tflat >= 22) & (tflat < cut)
        te = fin & (tflat >= cut) & (earn == 0)          # exclude earnings windows
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(F[tr]), y[tr])
        p = clf.predict_proba(sc.transform(F[te]))[:, 1]
        auc = roc_auc_score(y[te], p)
        print(f"  {label:<16} non-earnings ROC-AUC={auc:.3f}  (base {y[te].mean():.3f}, n={te.sum()})")


if __name__ == "__main__":
    main()
