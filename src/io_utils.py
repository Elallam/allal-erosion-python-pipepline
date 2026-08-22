"""
Raster I/O + alignment helpers. This module exists because the #1 silent bug in
GIS work is multiplying rasters that look fine but sit on slightly different grids.
Run EVERY input layer through `align_to_reference` against one master grid before
you do any RUSLE math. Do that and the rest is just numpy.

Mental model: a raster here is an xarray.DataArray with (.rio) georeferencing.
Strip the geo-stuff and it's a plain 2-D numpy array you already know how to use.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor on xarray)
import xarray as xr
import geopandas as gpd
from rasterio.enums import Resampling

from src.config import CRS, RES

_RESAMPLING = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "average": Resampling.average,
}


def read_raster(path: str | Path, band: int = 1) -> xr.DataArray:
    """Open a GeoTIFF as a 2-D DataArray (single band, masked nodata)."""
    da = rioxarray.open_rasterio(path, masked=True)
    if "band" in da.dims:
        da = da.sel(band=band, drop=True)
    return da


def write_raster(da: xr.DataArray, path: str | Path) -> Path:
    """Write a DataArray to a compressed GeoTIFF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Factor math (R, K, ...) inherits a multi-band 'long_name' from the 12-band
    # CHIRPS / 8-band SoilGrids sources; on a single-band result that count
    # mismatch makes the GeoTIFF writer raise. Drop the stale attribute.
    nbands = da.sizes.get("band", 1)
    lname = da.attrs.get("long_name")
    if isinstance(lname, (list, tuple)) and len(lname) != nbands:
        da = da.copy()
        da.attrs.pop("long_name", None)
    da.rio.to_raster(path, compress="deflate", tiled=True)
    return path


def make_reference_grid(template_path: str | Path) -> xr.DataArray:
    """
    Build the master grid every other layer aligns to. Reproject a chosen
    template (usually the watershed-clipped DEM) to the project CRS/resolution.
    """
    da = read_raster(template_path)
    return da.rio.reproject(CRS, resolution=RES, resampling=Resampling.bilinear)


def align_to_reference(
    da: xr.DataArray, reference: xr.DataArray, kind: str = "bilinear"
) -> xr.DataArray:
    """
    Snap `da` onto `reference`'s exact grid (CRS, resolution, extent, pixel
    registration). Use kind='nearest' for categorical layers (LULC/P), a
    continuous method otherwise. After this, da.values and reference.values are
    aligned element-for-element -> safe to multiply.
    """
    return da.rio.reproject_match(reference, resampling=_RESAMPLING[kind])


def load_watershed(path: str | Path) -> gpd.GeoDataFrame:
    """Load the watershed boundary and force it into the project CRS."""
    gdf = gpd.read_file(path)
    return gdf.to_crs(CRS)


def mask_to_watershed(da: xr.DataArray, watershed: gpd.GeoDataFrame) -> xr.DataArray:
    """Clip a raster to the watershed polygon; pixels outside become NaN."""
    return da.rio.clip(watershed.geometry, watershed.crs, drop=True)


def describe(da: xr.DataArray, name: str = "raster") -> None:
    """Quick sanity print: shape, CRS, resolution, value range."""
    arr = da.values
    print(
        f"{name:12s} shape={arr.shape} crs={da.rio.crs} "
        f"res={tuple(round(abs(r), 2) for r in da.rio.resolution())} "
        f"min={np.nanmin(arr):.3g} max={np.nanmax(arr):.3g}"
    )
