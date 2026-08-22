"""
RUSLE assembly:  A = R * K * LS * C * P   (t ha-1 yr-1)

Once the five factor rasters are aligned (src.io_utils.align_to_reference) this is
literally element-wise multiplication of numpy arrays carried inside DataArrays.
"""
from __future__ import annotations
import numpy as np
import xarray as xr

from src.config import RUSLE, CFG


def compute_A(R: xr.DataArray, K: xr.DataArray, LS: xr.DataArray,
              C: xr.DataArray, P: xr.DataArray) -> xr.DataArray:
    """Annual soil loss per pixel. All inputs must share one grid (assert first)."""
    for name, da in dict(R=R, K=K, LS=LS, C=C, P=P).items():
        if da.shape != R.shape:
            raise ValueError(f"{name} grid {da.shape} != R grid {R.shape}; align first")
    A = R * K * LS * C * P
    A.name = "soil_loss_t_ha_yr"
    return A


def reclassify_fao(A: xr.DataArray) -> xr.DataArray:
    """Bin soil loss into FAO severity classes (1..n) using config breaks."""
    breaks = CFG["fao_classes"]["breaks"]
    # np.digitize: class index = number of breaks the value exceeds. NOTE it maps
    # NaN to the TOP class, so re-apply A's mask afterwards or nodata pixels get
    # miscounted as the most-severe class.
    classed = xr.apply_ufunc(np.digitize, A, kwargs={"bins": breaks})
    classed = classed.where(A.notnull())
    classed.name = "fao_severity_class"
    return classed
