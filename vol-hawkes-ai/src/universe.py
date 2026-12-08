"""Sector universe + industry peer graph.

Loads a basket of single names (same GICS sector), computes per-name returns and
a robust jump-event stream, and builds a SPARSE peer graph used as the Hawkes
topology. The graph is built from the TRAIN window only (no look-ahead).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# A liquid semiconductor basket (GICS: Information Technology / Semiconductors).
SEMI = ["NVDA", "AMD", "INTC", "TSM", "AVGO", "QCOM", "MU", "TXN", "AMAT",
        "LRCX", "KLAC", "ADI", "MRVL", "NXPI", "ON", "MCHP", "SWKS", "TER"]

# Cross-sector replication baskets (for the early-warning robustness check).
BANKS = ["JPM", "BAC", "WFC", "C", "GS", "MS", "USB", "PNC", "TFC", "COF",
         "SCHW", "BK"]
ENERGY = ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "HES",
          "WMB", "KMI"]

SECTORS = {"semis": SEMI, "banks": BANKS, "energy": ENERGY}


def load_prices(tickers, start="2018-01-01", end=None, cache=None) -> pd.DataFrame:
    """Adjusted close panel (index=date, cols=tickers). Uses cache CSV if given."""
    if cache:
        import os
        if os.path.exists(cache):
            return pd.read_csv(cache, index_col=0, parse_dates=True)[tickers]
    import yfinance as yf
    px = yf.download(tickers, start=start, end=end, progress=False,
                     auto_adjust=True)["Close"][tickers]
    if cache:
        px.to_csv(cache)
    return px


def returns(px: pd.DataFrame) -> pd.DataFrame:
    return np.log(px).diff().dropna(how="all")


def peer_graph(rets: pd.DataFrame, cut: int, k: int = 4) -> tuple[np.ndarray, list[str]]:
    """Sparse, row-normalised peer adjacency from TRAIN-window return correlation.

    For each node keep its top-k correlated peers (excluding self); weight = the
    correlation, row-normalised so neighbour contributions are comparable. Using
    only rows [:cut] keeps the topology out of sample for the backtest.
    """
    names = list(rets.columns)
    R = rets.iloc[:cut].corr().to_numpy().copy()
    np.fill_diagonal(R, -np.inf)
    D = len(names)
    W = np.zeros((D, D))
    for i in range(D):
        nbr = np.argsort(R[i])[-k:]                      # top-k peers
        w = np.clip(R[i, nbr], 0, None)                  # keep positive corr only
        if w.sum() > 0:
            W[i, nbr] = w / w.sum()
    return W, names


def industry_graph(names, industries_csv, rets=None, cut=None, k=4) -> np.ndarray:
    """Real GICS-style block graph from a [ticker, industry] file.

    Within each industry block every name excites every peer (row-normalised). If
    a block is large this is dense within the block; to keep it comparable to the
    correlation graph you may optionally intersect with the top-k correlation
    neighbours (pass rets+cut).
    """
    ind = pd.read_csv(industries_csv, index_col=0).iloc[:, 0].to_dict()
    D = len(names)
    W = np.zeros((D, D))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j and ind.get(a) == ind.get(b):
                W[i, j] = 1.0
    if rets is not None and cut is not None:          # intersect with corr-kNN
        R = rets.iloc[:cut].corr().to_numpy().copy()
        np.fill_diagonal(R, -np.inf)
        keep = np.zeros_like(W)
        for i in range(D):
            keep[i, np.argsort(R[i])[-k:]] = 1.0
        W = W * keep
    rowsum = W.sum(1, keepdims=True)
    return np.divide(W, rowsum, out=np.zeros_like(W), where=rowsum > 0)


# Curated semiconductor supply-chain / business-relationship edges, from public
# industry knowledge (foundry<->fabless, equipment<->fabs, end-market peers).
# This is a hand-built proxy for a licensed supply-chain graph (FactSet SPLC /
# Bloomberg SPLC); it is documented and reproducible, not a proprietary feed.
SUPPLY_EDGES = [
    # TSMC foundry -> fabless customers
    ("TSM", "NVDA"), ("TSM", "AMD"), ("TSM", "AVGO"), ("TSM", "QCOM"),
    ("TSM", "MRVL"), ("TSM", "NXPI"), ("TSM", "MCHP"), ("TSM", "SWKS"),
    # equipment / test makers -> fabs & IDMs they sell to
    ("AMAT", "TSM"), ("AMAT", "INTC"), ("AMAT", "MU"), ("AMAT", "TXN"),
    ("AMAT", "ON"), ("AMAT", "NXPI"), ("AMAT", "MCHP"),
    ("LRCX", "TSM"), ("LRCX", "INTC"), ("LRCX", "MU"),
    ("KLAC", "TSM"), ("KLAC", "INTC"), ("KLAC", "MU"),
    ("TER", "TSM"), ("TER", "NVDA"), ("TER", "AMD"), ("TER", "QCOM"), ("TER", "AVGO"),
    # equipment peer cluster (co-move strongly)
    ("AMAT", "LRCX"), ("AMAT", "KLAC"), ("LRCX", "KLAC"),
    ("AMAT", "TER"), ("LRCX", "TER"), ("KLAC", "TER"),
    # analog / MCU / auto-industrial cluster
    ("ADI", "TXN"), ("ADI", "MCHP"), ("ADI", "NXPI"), ("ADI", "ON"),
    ("TXN", "MCHP"), ("TXN", "NXPI"), ("TXN", "ON"),
    ("MCHP", "NXPI"), ("MCHP", "ON"), ("NXPI", "ON"),
    # compute / AI and comms / networking end-markets
    ("NVDA", "AMD"), ("INTC", "AMD"), ("MU", "INTC"),
    ("AVGO", "QCOM"), ("AVGO", "MRVL"), ("QCOM", "MRVL"),
    ("QCOM", "SWKS"), ("AVGO", "SWKS"),
]


# AI-extracted weighted supply-chain topology. Each edge carries an LLM confidence
# of the business-relationship STRENGTH (0-1), unlike the binary SUPPLY_EDGES. This
# is the "text -> topology alignment" artifact: an LLM (here, the assistant) reading
# the sector produces relations AND calibrated edge weights. A production version
# would run a reproducible, GT-calibrated extraction pipeline over filings/news.
LLM_EDGES = {
    # TSMC foundry dependency (critical) -> fabless customers
    ("TSM", "NVDA"): 0.95, ("TSM", "AMD"): 0.95, ("TSM", "AVGO"): 0.90,
    ("TSM", "QCOM"): 0.90, ("TSM", "MRVL"): 0.90, ("TSM", "NXPI"): 0.55,
    ("TSM", "MCHP"): 0.45, ("TSM", "SWKS"): 0.45,
    # wafer-fab-equipment peers (very tight co-movement)
    ("AMAT", "LRCX"): 0.90, ("AMAT", "KLAC"): 0.88, ("LRCX", "KLAC"): 0.88,
    ("AMAT", "TER"): 0.70, ("LRCX", "TER"): 0.68, ("KLAC", "TER"): 0.68,
    # equipment -> fabs / IDMs (capex-driven)
    ("AMAT", "TSM"): 0.75, ("AMAT", "INTC"): 0.65, ("AMAT", "MU"): 0.70,
    ("LRCX", "TSM"): 0.75, ("LRCX", "INTC"): 0.65, ("LRCX", "MU"): 0.72,
    ("KLAC", "TSM"): 0.72, ("KLAC", "INTC"): 0.62, ("KLAC", "MU"): 0.70,
    ("TER", "NVDA"): 0.50, ("TER", "AMD"): 0.50, ("TER", "QCOM"): 0.48,
    # analog / MCU / auto-industrial cluster (shared end-markets)
    ("ADI", "TXN"): 0.72, ("ADI", "MCHP"): 0.70, ("ADI", "NXPI"): 0.66,
    ("ADI", "ON"): 0.60, ("TXN", "MCHP"): 0.66, ("TXN", "NXPI"): 0.60,
    ("TXN", "ON"): 0.55, ("MCHP", "NXPI"): 0.66, ("MCHP", "ON"): 0.60,
    ("NXPI", "ON"): 0.60,
    # compute / comms competitors & co-exposure
    ("NVDA", "AMD"): 0.85, ("INTC", "AMD"): 0.62, ("INTC", "NVDA"): 0.45,
    ("MU", "INTC"): 0.50, ("AVGO", "QCOM"): 0.62, ("AVGO", "MRVL"): 0.70,
    ("QCOM", "MRVL"): 0.62, ("QCOM", "SWKS"): 0.78, ("AVGO", "SWKS"): 0.58,
}


def llm_graph(names) -> np.ndarray:
    """Row-normalised adjacency from the LLM-extracted WEIGHTED edge list."""
    idx = {n: i for i, n in enumerate(names)}
    D = len(names)
    W = np.zeros((D, D))
    for (a, b), w in LLM_EDGES.items():
        if a in idx and b in idx:
            W[idx[a], idx[b]] = w
            W[idx[b], idx[a]] = w
    rowsum = W.sum(1, keepdims=True)
    return np.divide(W, rowsum, out=np.zeros_like(W), where=rowsum > 0)


# edges that are peer/competitor co-movement (symmetric); the rest of LLM_EDGES are
# directional supply links keyed (upstream supplier -> downstream customer).
PEER_EDGES = {
    ("AMAT", "LRCX"), ("AMAT", "KLAC"), ("LRCX", "KLAC"),
    ("AMAT", "TER"), ("LRCX", "TER"), ("KLAC", "TER"),
    ("ADI", "TXN"), ("ADI", "MCHP"), ("ADI", "NXPI"), ("ADI", "ON"),
    ("TXN", "MCHP"), ("TXN", "NXPI"), ("TXN", "ON"), ("MCHP", "NXPI"),
    ("MCHP", "ON"), ("NXPI", "ON"), ("NVDA", "AMD"), ("INTC", "AMD"),
    ("MU", "INTC"), ("AVGO", "QCOM"), ("AVGO", "MRVL"), ("QCOM", "MRVL"),
    ("QCOM", "SWKS"), ("AVGO", "SWKS"),
}


def llm_graph_directed(names, back: float = 0.3) -> np.ndarray:
    """Directed supply-chain graph: a downstream customer is excited by an upstream
    supplier's shock at full weight, the reverse (customer->supplier) only at `back`.
    Peer edges stay symmetric. W[i,j] = how much i is excited by j.
    """
    idx = {n: i for i, n in enumerate(names)}
    D = len(names)
    W = np.zeros((D, D))
    for (a, b), w in LLM_EDGES.items():
        if a not in idx or b not in idx:
            continue
        if (a, b) in PEER_EDGES or (b, a) in PEER_EDGES:
            W[idx[a], idx[b]] = w; W[idx[b], idx[a]] = w        # symmetric peer
        else:  # a = upstream supplier, b = downstream customer
            W[idx[b], idx[a]] = w                               # customer excited by supplier
            W[idx[a], idx[b]] = w * back                        # weak back-coupling
    rowsum = W.sum(1, keepdims=True)
    return np.divide(W, rowsum, out=np.zeros_like(W), where=rowsum > 0)


def supply_chain_graph(names) -> np.ndarray:
    """Row-normalised adjacency from the curated supply-chain edge list."""
    idx = {n: i for i, n in enumerate(names)}
    D = len(names)
    W = np.zeros((D, D))
    for a, b in SUPPLY_EDGES:
        if a in idx and b in idx:
            W[idx[a], idx[b]] = 1.0
            W[idx[b], idx[a]] = 1.0          # undirected business link
    rowsum = W.sum(1, keepdims=True)
    return np.divide(W, rowsum, out=np.zeros_like(W), where=rowsum > 0)


def build_graph(kind, rets, cut, names, industries_csv=None, k=4) -> np.ndarray:
    if kind == "industry":
        return industry_graph(names, industries_csv, k=k)
    if kind == "industry_corr":
        return industry_graph(names, industries_csv, rets=rets, cut=cut, k=k)
    if kind == "supply":
        return supply_chain_graph(names)
    if kind == "llm":
        return llm_graph(names)
    if kind == "llm_dir":
        return llm_graph_directed(names)
    return peer_graph(rets, cut, k=k)[0]              # "corr" (default)


def jump_events(rets: pd.DataFrame, window: int = 63, k: float = 2.5) -> list[np.ndarray]:
    """Per-name list of jump-day indices (robust MAD threshold, as in hawkes.py)."""
    from .hawkes import detect_jumps
    out = []
    idx = np.arange(len(rets), dtype=float)
    for c in rets.columns:
        mask = detect_jumps(rets[c].to_numpy(), window=window, k=k)
        out.append(idx[mask])
    return out


def jump_marks(rets: pd.DataFrame, window: int = 63, k: float = 2.5):
    """Return (events, marks): marks = jump magnitude in robust (MAD) units, so a
    bigger shock carries more excitation in a marked Hawkes."""
    from .hawkes import detect_jumps
    idx = np.arange(len(rets), dtype=float)
    events, marks = [], []
    for c in rets.columns:
        r = rets[c].to_numpy()
        mask = detect_jumps(r, window=window, k=k)
        s = pd.Series(r)
        med = s.rolling(window, min_periods=10).median()
        mad = (s - med).abs().rolling(window, min_periods=10).median()
        scale = (1.4826 * mad).bfill().replace(0.0, np.nan).bfill()
        mk = (s.abs() / scale).to_numpy()[mask]
        events.append(idx[mask]); marks.append(mk)
    return events, marks
