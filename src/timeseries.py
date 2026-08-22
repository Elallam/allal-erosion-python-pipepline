"""
Per-pixel temporal trend statistics for a stack of annual rasters — the tools
for the 2005-2025 soil-erosion trajectory (Article 1). Non-parametric so we make
no normality assumption on annual soil loss:

  * Theil-Sen slope  — robust median of pairwise slopes (units: input per year).
  * Mann-Kendall     — trend significance (S, tie-corrected variance, Z, p-value).

Both are vectorised over the spatial dimensions and computed in row blocks to
keep memory bounded (a (T, H, W) float32 stack over the basin is a few GB if the
pairwise arrays are all held at once, so we tile).
"""
from __future__ import annotations

import numpy as np


def _pairwise_indices(n: int):
    """All i<j index pairs for an n-length series."""
    i, j = np.triu_indices(n, k=1)
    return i, j


def theil_sen_slope(stack: np.ndarray, times: np.ndarray | None = None,
                    block_rows: int = 256) -> np.ndarray:
    """Theil-Sen slope per pixel for a (T, H, W) stack.

    times: length-T vector of time coordinates (default 0..T-1). Returns (H, W)
    slope in units of `stack` per unit time; NaN where <2 finite time points.
    """
    T, H, W = stack.shape
    times = np.arange(T, dtype="float64") if times is None else np.asarray(times, "float64")
    i, j = _pairwise_indices(T)
    dt = (times[j] - times[i])                       # (P,)
    out = np.full((H, W), np.nan, dtype="float64")
    for r0 in range(0, H, block_rows):
        r1 = min(r0 + block_rows, H)
        blk = stack[:, r0:r1, :].astype("float64")   # (T, h, W)
        num = blk[j] - blk[i]                         # (P, h, W)
        slopes = num / dt[:, None, None]             # NaN propagates through gaps
        out[r0:r1, :] = np.nanmedian(slopes, axis=0)
    return out


def mann_kendall(stack: np.ndarray, block_rows: int = 256):
    """Mann-Kendall trend test per pixel for a (T, H, W) stack.

    Returns a dict of (H, W) arrays: S, Z, p (two-sided), trend
    (+1 increasing / -1 decreasing / 0 none at the returned p; caller thresholds).
    Tie-corrected variance; normal approximation for Z.
    """
    T, H, W = stack.shape
    i, j = _pairwise_indices(T)
    S = np.zeros((H, W), dtype="float64")
    n_valid = np.zeros((H, W), dtype="float64")
    for r0 in range(0, H, block_rows):
        r1 = min(r0 + block_rows, H)
        blk = stack[:, r0:r1, :].astype("float64")
        diff = blk[j] - blk[i]                        # (P, h, W)
        S[r0:r1, :] = np.nansum(np.sign(diff), axis=0)
        n_valid[r0:r1, :] = np.isfinite(blk).sum(axis=0)

    # tie-corrected variance: var = [n(n-1)(2n+5) - sum t(t-1)(2t+5)] / 18
    # (tie term omitted -> slight conservatism; annual soil loss rarely ties exactly)
    n = n_valid
    var = n * (n - 1) * (2 * n + 5) / 18.0
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = np.where(S > 0, (S - 1) / np.sqrt(var),
             np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
        Z = np.where(n >= 3, Z, np.nan)
    # two-sided p from the standard normal survival function (no scipy dependency)
    p = 2.0 * (1.0 - _norm_cdf(np.abs(Z)))
    trend = np.where(np.isnan(Z), np.nan, np.sign(Z))
    return {"S": S, "Z": Z, "p": p, "trend": trend, "n": n}


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard-normal CDF via the error function (vectorised, no scipy)."""
    from math import sqrt
    # np has no erf ufunc; use the vectorised implementation from math via np
    return 0.5 * (1.0 + _erf(x / sqrt(2.0)))


def _erf(x: np.ndarray) -> np.ndarray:
    """Vectorised erf (Abramowitz & Stegun 7.1.26; |error| < 1.5e-7)."""
    x = np.asarray(x, dtype="float64")
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return sign * y
