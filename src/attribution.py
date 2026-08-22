"""
Spatially-explicit LMDI attribution of RUSLE soil-loss change — the novelty of
Article 1. Because RUSLE is multiplicative, the change in soil loss decomposes
EXACTLY (zero residual) into per-factor contributions via the Logarithmic Mean
Divisia Index. This is the part that plays to your strengths: it's all numpy.

    delta_A = A_t1 - A_t0 = dA_R + dA_C + dA_P        (K, LS assumed time-invariant)
    dA_X    = L(A_t1, A_t0) * ln(X_t1 / X_t0)
    L(a, b) = (a - b) / (ln a - ln b),   L(a, a) = a
"""
from __future__ import annotations
import numpy as np
import xarray as xr


def logarithmic_mean(a: xr.DataArray | np.ndarray,
                     b: xr.DataArray | np.ndarray):
    """Element-wise logarithmic mean, with the L(a,a)=a limit handled."""
    a = xr.DataArray(a) if not isinstance(a, xr.DataArray) else a
    b = xr.DataArray(b) if not isinstance(b, xr.DataArray) else b
    valid = (a > 0) & (b > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = (a - b) / (np.log(a) - np.log(b))
    L = L.where(a != b, a)          # limit when equal
    return L.where(valid)            # undefined where a<=0 or b<=0 -> NaN


def lmdi_contribution(A_t1, A_t0, X_t1, X_t0):
    """Per-pixel contribution of one factor X to the total soil-loss change."""
    L = logarithmic_mean(A_t1, A_t0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log(X_t1 / X_t0)
    return L * ratio


def decompose(A_t0, A_t1, R_t0, R_t1, C_t0, C_t1, P_t0, P_t1) -> xr.Dataset:
    """
    Full attribution. Returns a Dataset of:
      delta_A   total change
      dA_R      climate-driven (rainfall erosivity)
      dA_C, dA_P land-cover-driven
      climate, land_cover  grouped contributions
      residual  delta_A - (dA_R + dA_C + dA_P)   -> should be ~0 everywhere
    """
    dA_R = lmdi_contribution(A_t1, A_t0, R_t1, R_t0)
    dA_C = lmdi_contribution(A_t1, A_t0, C_t1, C_t0)
    dA_P = lmdi_contribution(A_t1, A_t0, P_t1, P_t0)
    delta_A = A_t1 - A_t0
    climate = dA_R
    land_cover = dA_C + dA_P
    residual = delta_A - (dA_R + dA_C + dA_P)
    return xr.Dataset(
        dict(delta_A=delta_A, dA_R=dA_R, dA_C=dA_C, dA_P=dA_P,
             climate=climate, land_cover=land_cover, residual=residual)
    )


def dominant_driver(ds: xr.Dataset) -> xr.DataArray:
    """
    Six-category headline map:
      1 climate-intensifying   2 climate-recovering
      3 landcover-intensifying 4 landcover-recovering
      5 mixed-intensifying     6 mixed-recovering
    'mixed' = the two drivers are within 10% of each other in magnitude.
    """
    c = np.abs(ds["climate"])
    l = np.abs(ds["land_cover"])
    intensify = ds["delta_A"] > 0
    close = np.abs(c - l) <= 0.10 * np.maximum(c, l)

    cls = xr.full_like(ds["delta_A"], np.nan)
    climate_dom = (c > l) & ~close
    land_dom = (l >= c) & ~close
    cls = cls.where(~(climate_dom & intensify), 1)
    cls = cls.where(~(climate_dom & ~intensify), 2)
    cls = cls.where(~(land_dom & intensify), 3)
    cls = cls.where(~(land_dom & ~intensify), 4)
    cls = cls.where(~(close & intensify), 5)
    cls = cls.where(~(close & ~intensify), 6)
    cls.name = "dominant_driver"
    return cls


def factorial_scenarios(rusle_fn, factors_t0: dict, factors_t1: dict) -> dict:
    """
    Cross-check via the 2x2 factorial (R held at t0/t1, C&P at t0/t1).
      A: baseline | B: climate only | C: land-cover only | D: full
    interaction = D - A - (B - A) - (C - A). Should be small vs LMDI terms.
    `rusle_fn` is a callable (R,K,LS,C,P)->A, e.g. src.rusle.compute_A.
    """
    K, LS = factors_t0["K"], factors_t0["LS"]
    A = rusle_fn(factors_t0["R"], K, LS, factors_t0["C"], factors_t0["P"])
    B = rusle_fn(factors_t1["R"], K, LS, factors_t0["C"], factors_t0["P"])
    Cc = rusle_fn(factors_t0["R"], K, LS, factors_t1["C"], factors_t1["P"])
    D = rusle_fn(factors_t1["R"], K, LS, factors_t1["C"], factors_t1["P"])
    interaction = D - A - (B - A) - (Cc - A)
    return dict(A=A, B=B, C=Cc, D=D,
                climate_effect=B - A, landcover_effect=Cc - A,
                interaction=interaction)
