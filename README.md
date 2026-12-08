# vol-hawkes-ai — supply-chain topology + Hawkes for cross-stock vol-spike early warning

Integrating mature pieces (a point process, a graph, LLM relation extraction) into
one complete system that runs on **free public data**, to answer one question well:

> **For each stock, predict whether it will have a volatility spike (a detected jump)
> within the next H days** — and show the signal is leading, beats the obvious
> baselines, and reflects genuine cross-company contagion.

This is a core-only package: the validated early-warning pipeline and its evidence.
Exploratory tracks that did not pan out were removed; their honest findings are kept
as text under "Explorations ruled out".

---

## Quick start

```bash
pip install -r requirements.txt     # numpy, pandas, scipy, scikit-learn, matplotlib
# (yfinance only needed to refresh prices; cached CSVs ship in data/)

python run_earlywarn.py  --graph llm --horizon 5     # the core early-warning result
python run_earnctrl.py   --graph llm --horizon 5     # beats an earnings calendar
python run_crosssector.py --horizon 5                # significance + replication
python run_graphcompare.py --horizon 5               # which graph (corr/GICS/supply/LLM)
python run_directions.py --horizon 5                 # factor-residual, directed/marked, risk-mgmt, walk-forward
python run_sector.py     --graph supply              # contagion fit + sector plots
```

---

## Method

**1. Events.** A vol "spike" = a day whose |return| exceeds 2.5× a rolling **MAD**
(median abs. deviation, 63-day). MAD (not std) is used so a burst of big moves does
not inflate the threshold and hide the later, self-excited jumps.

**2. Topology (the supply-chain graph).** Nodes = companies, edges = supply-chain /
business relationships with confidence weights, **extracted by AI** from sector
knowledge (`universe.LLM_EDGES`). We verified this graph beats a price-correlation
graph and a GICS-industry graph for prediction (see graph comparison).

**3. Network Hawkes.** Each node's conditional intensity

```
lambda_i(t) = mu_i + a_self * S_i(t) + a_nbr * sum_j W[i,j] * S_j(t)
S_j(t) = sum_{t^j_k < t} beta * exp(-beta (t - t^j_k))
```

is literally a forward probability of the next event: self-excitation (own clustering)
plus contagion flowing only along graph edges (O(|E|), not O(D^2) — the point that
makes it estimable on sparse data). On real semis: total branching ≈ 0.58, ~half from
sector contagion. A logistic on HAR vol features + self-intensity + contagion gives
the per-name spike probability.

---

## Evidence (semiconductors, out-of-sample, next 5 days, base rate 15.5%)

```
model             ROC-AUC  PR-AUC  prec@10%  lift
HAR (vol level)     0.536   0.165    0.156    1.01   <- almost useless for timing
HAR+selfHawkes      0.625   0.242    0.282    1.82   <- Hawkes is the native predictor
HAR+contagion       0.659   0.270    0.331    2.13   <- topology adds real lift
```

The result survives a stacked set of harder tests:

- **Beats an earnings calendar** (`run_earnctrl.py`): given the real earnings dates as
  a feature, the network still lifts 0.590 → 0.702 (ΔAUC +0.11, p≈0); and on
  **non-earnings (unscheduled) spikes** HAR is random (0.52) while HAR+contagion = 0.66.
- **Genuine lead-lag, not just common factor** (`run_directions.py`): after removing the
  sector factor (PCA), the contagion gain shrinks +0.124 → +0.052 but stays significant
  (p≈0). ~40% is real idiosyncratic contagion.
- **Stable across time** (walk-forward): contagion gain positive in 5/5 expanding splits
  (mean +0.08); HAR alone is unstable (sometimes < 0.5).
- **AI graph structure helps** (`run_graphcompare.py`): the LLM / supply-chain graph beats
  the correlation graph (+0.013, p≈0) and the GICS graph (+0.011, p≈0); edge *weights*
  tie the binary supply map (no extra gain).
- **Descriptive contagion**: a stock is ~2× more likely to spike right after a peer
  spikes (22.4% vs 11.7% at H=5).

### What each component contributes

| component | verdict |
|---|---|
| Hawkes self-intensity | ⭐ large (0.54 → 0.63) |
| contagion (topology)  | ✅ real, significant, stable — **sector-specific** |
| AI graph structure    | ✅ beats correlation / GICS graphs |
| marked (jump size)    | ◐ tiny but significant (+0.003) |
| edge direction        | ✗ no gain |
| AI news sentiment     | ✗ no gain (see ruled out) |

---

## Honest limitations

- **Sector-specific.** Significant in semis (p≈0); **null in banks** (p=0.85 — common
  macro factor, not supply-chain lead-lag); partial in energy. Contagion-prediction
  works where there is real network coupling.
- Only ~40% of the raw contagion gain is genuine lead-lag; the rest is common factor.
- Lead time is a few days, not weeks.
- Single sector, single sample, no transaction costs; historical out-of-sample
  backtest, not a live system. "Non-earnings" spikes may still include other
  foreseeable events (product launches, macro prints).
- **Risk-management use works but is HAR-driven**: de-risking on spike pressure cuts
  vol (0.35→0.30) and drawdown (−0.50→−0.38) keeping return, but contagion does not
  improve the portfolio-level de-risk decision (its value is cross-sectional).

---

## Explorations ruled out (code removed, findings kept)

- **Vol-level forecasting**: VIX / implied vol dominates; Hawkes/topology add nothing.
- **Single-name vol trading (long-short book, straddles)**: no free per-name *implied*
  vol to serve as the traded premium; using realized vol as a proxy manufactures a
  Sharpe-17 **artifact** that collapses to −7 once the premium is detached. Needs a
  paid IV surface (OptionMetrics / ORATS).
- **Earnings IV-crush backtest**: the free per-expiry option data (DoltHub) is too
  sparse/flaky historically; the 30-day IV risk-premium (sell vol into earnings, implied
  > realized) is real but tenor-diluted. Method correct, data wall.
- **AI news sentiment as a feature**: FinBERT per-name sentiment, volume and extremity
  all failed to improve spike prediction — AI's useful role is the graph *structure*,
  not node sentiment.

---

## Layout

```
vol-hawkes-ai/
├── run_earlywarn.py    # core early-warning + AI-news tier (dormant unless a sentiment CSV is present)
├── run_earnctrl.py     # earnings-calendar-controlled test
├── run_crosssector.py  # significance (bootstrap) + semis/banks/energy replication
├── run_graphcompare.py # corr vs GICS vs supply vs LLM-weighted topology
├── run_directions.py   # factor-residual + directed/marked Hawkes + risk-mgmt + walk-forward
├── run_sector.py       # graph Hawkes fit, contagion share, pooled backtest + plots
├── src/
│   ├── universe.py     # baskets, returns, graphs (corr/industry/supply/llm/llm_dir), jumps+marks
│   ├── hawkes.py       # robust MAD jump detection, univariate MLE
│   ├── mvhawkes.py     # graph-structured multivariate Hawkes (fit / intensity / marks / sim)
│   ├── earlywarn.py    # labels, features, metrics, bootstrap, walk-forward, earnings/news hooks
│   ├── panel.py        # pooled cross-stock forecast + contagion backtest
│   ├── factors.py      # PCA factor residualization
│   └── riskmgmt.py     # spike-pressure exposure scaling
├── data/               # cached prices (semis/banks/energy), VIX, industries, earnings dates
└── output/             # earlywarn_pr, sector_01_graph, sector_02_contagion
```

## Data sources (all free)
yfinance (prices, VIX, earnings dates, GICS industry); the supply-chain graph is
AI-extracted (documented in `universe.LLM_EDGES`). Free ≠ freely licensed for
commercial use — yfinance/Yahoo terms restrict redistribution.
