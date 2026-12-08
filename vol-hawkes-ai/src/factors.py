"""Factor residualization: strip the common (sector/market) factor from returns.

If the contagion signal still predicts spikes in the RESIDUALS, it is genuine
idiosyncratic lead-lag contagion, not just everyone moving together on a shared
factor. This is the honest discriminator behind the semis-yes / banks-no result.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def residualize(rets: pd.DataFrame, n_factors: int = 1) -> pd.DataFrame:
    """Regress each name on the top-`n_factors` PCA factors of the panel and return
    the residual returns. PC1 is essentially the equal-weight sector move.
    """
    R = rets.to_numpy()
    R = R - R.mean(0, keepdims=True)
    # PCA via SVD on the (demeaned) return panel
    U, S, Vt = np.linalg.svd(np.nan_to_num(R), full_matrices=False)
    F = U[:, :n_factors] * S[:n_factors]          # factor scores (T, k)
    load = Vt[:n_factors]                          # loadings (k, N)
    common = F @ load                              # (T, N) common component
    resid = R - common
    return pd.DataFrame(resid, index=rets.index, columns=rets.columns)
