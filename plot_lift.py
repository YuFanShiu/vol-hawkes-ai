"""Lift / hit-rate bar chart for the early-warning claim.

If you flag the top-X% highest-risk stock-days, what fraction actually spike within
5 days? Shown for HAR vs +self-Hawkes vs +contagion, against the base rate. This is
the "which stocks will spike" value of the supply-chain network (claim 1).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import universe as u, mvhawkes as mv, earlywarn as ew

OUT = os.path.join(os.path.dirname(__file__), "output")
CACHE = os.path.join(os.path.dirname(__file__), "data", "semi_prices.csv")
IND = os.path.join(os.path.dirname(__file__), "data", "industries.csv")

px = u.load_prices(u.SEMI, cache=CACHE)
rets = u.returns(px)
T = len(rets); cut = int(T * 0.6)
W = u.build_graph("llm", rets, cut, list(rets.columns), industries_csv=IND)
events = u.jump_events(rets, window=63, k=2.5)
params = mv.fit([e[e < cut] for e in events], W, float(cut))
data = ew.build(rets, events, W, params, horizon=5)
res = ew.run(data, 0.6)

tiers = ["HAR", "HAR+selfHawkes", "HAR+contagion"]
labels = ["HAR\n(vol level)", "+ self-Hawkes", "+ supply-chain\ncontagion"]
fracs = [0.05, 0.10, 0.20]
base = float(res["y_te"].mean())


def precision_at(y, p, frac):
    k = max(int(len(p) * frac), 1)
    return float(y[np.argsort(p)[-k:]].mean())


vals = {t: [precision_at(*res["preds"][t], f) for f in fracs] for t in tiers}

colors = ["#9aa5b1", "#4c78a8", "#e45756"]
x = np.arange(len(fracs)); wbar = 0.26
fig, ax = plt.subplots(figsize=(9, 5.2))
for i, t in enumerate(tiers):
    bars = ax.bar(x + (i - 1) * wbar, vals[t], wbar, label=labels[i], color=colors[i])
    for b, v in zip(bars, vals[t]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01,
                f"{v*100:.0f}%\n{v/base:.1f}x", ha="center", va="bottom", fontsize=8)
ax.axhline(base, ls="--", color="#444", lw=1)
ax.text(len(fracs) - 1 + 0.35, base, f" base rate {base*100:.0f}%",
        va="center", fontsize=8, color="#444")
ax.set_xticks(x); ax.set_xticklabels([f"flag top {int(f*100)}%" for f in fracs])
ax.set_ylabel("share of flagged names that spike within 5 days")
ax.set_title("Vol-spike early warning: hit-rate & lift of the riskiest flagged stocks "
             "(out-of-sample)")
ax.set_ylim(0, max(max(v) for v in vals.values()) * 1.25)
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/earlywarn_lift.png", dpi=130)
print("saved", f"{OUT}/earlywarn_lift.png  base={base:.3f}")
for t in tiers:
    print(t, [f"{v*100:.0f}% ({v/base:.1f}x)" for v in vals[t]])
