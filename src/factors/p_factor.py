"""P - support practice.  Source: LULC (+ slope for cropland).

Two-tier model:
  1. Per-class base: P = p_lookup[class] (default = rusle.P.default, i.e. 1.0 =
     no practice). Non-agricultural classes normally stay at 1.0.
  2. Cropland override (optional): where the LULC class == `cropland_code`, P is
     taken from a land-use x slope table (Wischmeier & Smith 1978) so that
     cultivated land on gentle slopes (assumed contour/terrace practice) gets a
     lower P than steep cropland. Pass `slope_pct` (percent, master grid) and
     `slope_p_table` to enable; omit them to fall back to the flat per-class map.

Use NEAREST resampling upstream for the categorical LULC -> P mapping.
"""
import numpy as np
import xarray as xr
from src.config import RUSLE


def _slope_to_P(slope_pct: xr.DataArray, table) -> xr.DataArray:
    """Map slope (%) -> P via `table` = list of (upper_bound_pct, P) ascending.

    A pixel gets the P of the first band whose upper bound it falls at/below;
    the last entry should use float('inf') as a catch-all for the steepest land.
    """
    out = xr.full_like(slope_pct, np.nan, dtype="float64")
    prev = -np.inf
    for upper, value in table:
        band = (slope_pct > prev) & (slope_pct <= upper)
        out = out.where(~band, float(value))
        prev = upper
    return out


def compute_P(
    lulc: xr.DataArray,
    p_lookup: dict,
    slope_pct: xr.DataArray | None = None,
    cropland_code: int | None = None,
    slope_p_table=None,
) -> xr.DataArray:
    """LULC (+ optional slope) -> P (dimensionless).

    p_lookup: {class_code: P_value}. Unlisted classes get rusle.P.default.
    If `slope_pct`, `cropland_code` and `slope_p_table` are all given, cropland
    pixels are overridden with the slope-class P (see module docstring).

    `lulc` (and `slope_pct`) must already be on the master grid; align the LULC
    with align_to_reference(..., 'nearest'). NoData in `lulc` stays NoData in P.
    """
    default = float(RUSLE["P"]["default"])
    P = xr.full_like(lulc, default, dtype="float64")
    for code, value in p_lookup.items():
        P = P.where(lulc != code, float(value))

    if slope_pct is not None and cropland_code is not None and slope_p_table:
        crop_P = _slope_to_P(slope_pct, slope_p_table)
        P = P.where(lulc != cropland_code, crop_P)

    P = P.where(lulc.notnull())          # preserve the categorical nodata mask
    P.name = "P_factor"
    return P
