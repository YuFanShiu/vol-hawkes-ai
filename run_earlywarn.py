"""Cross-sectional vol-spike early-warning driver.

    python run_earlywarn.py --graph supply --horizon 5

Predicts, each day, which semis will have a vol spike within the next H days.
Compares HAR vs +self-Hawkes vs +sector-contagion (Hawkes fit on train only),
scored out-of-sample by ROC-AUC, PR-AUC, precision@top-decile and lift.
"""
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from src import universe as u, mvhawkes as mv, earlywarn as ew

OUT = os.path.join(os.path.dirname(__file__), "output")
CACHE = os.path.join(os.path.dirname(__file__), "data", "semi_prices.csv")
IND = os.path.join(os.path.dirname(__file__), "data", "industries.csv")
os.makedirs(OUT, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="supply",
                    choices=["corr", "industry", "industry_corr", "supply", "llm"])
    ap.add_argument("--jump-k", type=float, default=2.5)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.6)
    args = ap.parse_args()

    print(f"\n=== vol-spike early warning (next {args.horizon} days) ===\n")
    px = u.load_prices(u.SEMI, cache=CACHE)
    rets = u.returns(px)
    T = len(rets); cut = int(T * args.train_frac); names = list(rets.columns)
    W = u.build_graph(args.graph, rets, cut, names, industries_csv=IND)
    events = u.jump_events(rets, window=63, k=args.jump_k)
    params = mv.fit([e[e < cut] for e in events], W, float(cut))     # train-only fit
    print(f"graph={args.graph} | contagion share={100*params['contagion_share']:.0f}% (train-fit)")

    # optional AI news feature (per-name daily FinBERT sentiment)
    news_panel = None
    news_csv = os.path.join(os.path.dirname(__file__), "data", "daily_sentiment_semis.csv")
    if os.path.exists(news_csv):
        nd = pd.read_csv(news_csv, parse_dates=["date"])
        news_panel = nd.pivot_table(index="date", columns="symbol", values="sentiment")

    data = ew.build(rets, events, W, params, horizon=args.horizon, news_panel=news_panel)
    pc = ew.peer_conditional(data)
    print(f"\nContagion sanity: P(spike | a peer spiked in last {pc['lookback']}d) = "
          f"{pc['spike_rate_after_peer']}  vs  P(spike | no peer) = {pc['spike_rate_no_peer']}")

    extra = None
    if "news" in data:
        extra = {"HAR+contagion+AI": ["rv_d", "rv_w", "rv_m", "lam_self", "lam_full", "news"]}
        print(f"AI news feature: covers {100*data['news_cover']:.0f}% of names")

    res = ew.run(data, args.train_frac, extra_tiers=extra)
    print("\n--- out-of-sample (base rate = "
          f"{list(res['metrics'].values())[0]['base_rate']}) ---")
    print(f"{'model':<22}{'ROC-AUC':>9}{'PR-AUC':>8}{'prec@10%':>10}{'lift':>7}")
    for label, m in res["metrics"].items():
        print(f"{label:<22}{m['roc_auc']:>9.3f}{m['pr_auc']:>8.3f}{m['prec@10%']:>10.3f}{m['lift']:>7.2f}")

    print("\n--- significance (paired bootstrap, ROC-AUC) ---")
    b1 = ew.bootstrap_auc_diff(res, "HAR", "HAR+contagion")
    print(f"  contagion vs HAR:  dAUC={b1['delta_auc']:+.4f}  95%CI={b1['ci95']}  p={b1['p_value']}")
    if extra:
        b2 = ew.bootstrap_auc_diff(res, "HAR+contagion", "HAR+contagion+AI")
        print(f"  +AI vs contagion:  dAUC={b2['delta_auc']:+.4f}  95%CI={b2['ci95']}  p={b2['p_value']}")
        # fair test: restrict to the names that actually have news
        from sklearn.metrics import roc_auc_score
        covered = [j for j, c in enumerate(names) if ("news" in data) and (data["news"][:, j] != 0).any()]
        mask = np.isin(res["name_idx_te"], covered)
        y_c = res["y_te"][mask]
        if y_c.min() != y_c.max():
            a_con = roc_auc_score(y_c, res["preds"]["HAR+contagion"][1][mask])
            a_ai = roc_auc_score(y_c, res["preds"]["HAR+contagion+AI"][1][mask])
            cov_names = [names[j] for j in covered]
            print(f"\n  AI fair test on covered names {cov_names} ({mask.sum()} test rows):")
            print(f"    HAR+contagion ROC-AUC={a_con:.3f}  ->  +AI ROC-AUC={a_ai:.3f}  "
                  f"(dAUC={a_ai-a_con:+.3f})")

    _plot(res)
    print(f"\nPR curves -> {OUT}/earlywarn_pr.png\n")


def _plot(res):
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, (y, p) in res["preds"].items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, lw=1.3, label=f"{label} (PR-AUC {res['metrics'][label]['pr_auc']})")
    base = list(res["metrics"].values())[0]["base_rate"]
    ax.axhline(base, color="grey", ls="--", lw=0.8, label=f"base rate {base}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title("Vol-spike early warning — precision/recall (out-of-sample)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(f"{OUT}/earlywarn_pr.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
