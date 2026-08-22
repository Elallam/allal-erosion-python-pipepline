"""C - cover management.  Source: NDVI (Landsat via GEE).
Method: Van der Knijff (2000):  C = exp(-alpha * NDVI / (beta - NDVI)),
alpha=2, beta=1 (config: rusle.C). Clamp NDVI < 1 to avoid blow-up.
C is physically bounded to [0, 1]; negative-NDVI pixels (water/bare) would
otherwise yield C > 1 and inflate soil loss, so the result is clamped."""
import numpy as np, xarray as xr
from src.config import RUSLE

def compute_C(ndvi: xr.DataArray) -> xr.DataArray:
    a, b = RUSLE["C"]["alpha"], RUSLE["C"]["beta"]
    ndvi = ndvi.clip(max=0.999)
    C = np.exp(-a * ndvi / (b - ndvi))
    C = C.clip(min=0.0, max=1.0)
    C.name = "C_factor"
    return C
