"""LS - slope length & steepness.  Source: DEM (SRTM/ASTER).
Method: Moore & Burch (1986):
  LS = (FlowAcc*cell/22.13)^0.4 * (sin(slope_rad)/0.0896)^1.3
Fill-depressions + D8 flow accumulation + slope via richdem (numpy-native).
Exponents in config: rusle.LS.{flowacc_exponent, slope_exponent}."""
from __future__ import annotations

import numpy as np
import xarray as xr

from src.config import RUSLE

_NODATA = -9999.0


def _flow_acc_and_slope(dem: xr.DataArray, fill: bool):
    """Return (flow_accumulation_cells, slope_radians, nodata_mask) numpy arrays.

    Uses richdem: depression filling (epsilon, so flats still route), D8
    accumulation (each cell weighted 1), and Horn slope in radians. richdem reads
    the cell size from the DEM's geotransform, so slope comes out in real units.
    """
    try:
        import richdem as rd
    except ImportError as e:  # noqa: BLE001
        raise ImportError(
            "compute_LS needs richdem (conda install -c conda-forge richdem)"
        ) from e

    z = dem.values.astype("float64")
    mask = ~np.isfinite(z)
    arr = rd.rdarray(np.where(mask, _NODATA, z), no_data=_NODATA)
    a = dem.rio.transform()
    arr.geotransform = (a.c, a.a, a.b, a.f, a.d, a.e)   # GDAL order

    if fill:
        arr = rd.FillDepressions(arr, epsilon=True, in_place=False)
    acc = np.asarray(rd.FlowAccumulation(arr, method="D8"), dtype="float64")
    slope = np.asarray(
        rd.TerrainAttribute(arr, attrib="slope_radians"), dtype="float64"
    )
    return acc, slope, mask


def compute_slope_percent(dem: xr.DataArray) -> xr.DataArray:
    """DEM (m, on the master grid) -> slope in PERCENT (100*rise/run).

    Horn slope via richdem (reads cell size from the geotransform). Used by the
    P factor's land-use x slope table for cropland. NaN where the DEM is NaN.
    """
    try:
        import richdem as rd
    except ImportError as e:  # noqa: BLE001
        raise ImportError(
            "compute_slope_percent needs richdem (conda install -c conda-forge richdem)"
        ) from e

    z = dem.values.astype("float64")
    mask = ~np.isfinite(z)
    arr = rd.rdarray(np.where(mask, _NODATA, z), no_data=_NODATA)
    a = dem.rio.transform()
    arr.geotransform = (a.c, a.a, a.b, a.f, a.d, a.e)   # GDAL order
    slope = np.asarray(
        rd.TerrainAttribute(arr, attrib="slope_percentage"), dtype="float64"
    )
    slope[mask] = np.nan

    out = xr.DataArray(slope, coords=dem.coords, dims=dem.dims)
    if dem.rio.crs is not None:
        out = out.rio.write_crs(dem.rio.crs)
    out.name = "slope_percent"
    return out


def compute_LS(dem: xr.DataArray, fill: bool = True) -> xr.DataArray:
    """DEM (m, on the master grid) -> LS (dimensionless).

    Moore & Burch (1986). `fill=True` conditions the DEM (fill depressions /
    resolve flats) before flow routing — skip only if your DEM is already
    hydrologically conditioned.
    """
    cfg = RUSLE["LS"]
    cell = float(cfg.get("cell_size", 30))
    m = cfg["flowacc_exponent"]   # 0.4
    n = cfg["slope_exponent"]     # 1.3

    acc, slope_rad, mask = _flow_acc_and_slope(dem, fill)

    with np.errstate(invalid="ignore"):
        ls = (acc * cell / 22.13) ** m * (np.sin(slope_rad) / 0.0896) ** n
    ls[mask] = np.nan

    LS = xr.DataArray(ls, coords=dem.coords, dims=dem.dims)
    if dem.rio.crs is not None:
        LS = LS.rio.write_crs(dem.rio.crs)
    LS.name = "LS_factor"
    return LS
