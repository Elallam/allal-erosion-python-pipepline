"""
Delineate the Allal El Fassi watershed from the downloaded DEM.

    python -m scripts.delineate_watershed
    python -m scripts.delineate_watershed --lon -4.6772 --lat 33.9314 --snap 250

Pour point = the Allal El Fassi dam (33°55'53"N 4°40'38"W); the watershed is
everything draining to it. Uses WhiteboxTools (version-proof) on the DEM
reprojected to the project CRS/resolution, then writes the boundary polygon to
`data/boundary/allal_watershed.geojson` (which notebooks 00/01 pick up
automatically). Warns if the basin reaches the DEM edge — that means the
download AOI (`config aoi.bbox`) was too small and you should widen it and
re-download the DEM.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import Point, shape

from src.config import CRS, PATHS
from src import io_utils

# Barrage Allal El Fassi (decimal degrees, EPSG:4326)
DAM_LON, DAM_LAT = -4.6772, 33.9314


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lon", type=float, default=DAM_LON, help="pour-point longitude")
    ap.add_argument("--lat", type=float, default=DAM_LAT, help="pour-point latitude")
    ap.add_argument("--snap", type=float, default=250.0,
                    help="snap pour point to the biggest stream within this many m")
    ap.add_argument("--dem", default=str(PATHS["raw"] / "dem" / "dem_glo30.tif"))
    args = ap.parse_args(argv)

    dem_path = args.dem
    if not __import__("pathlib").Path(dem_path).exists():
        sys.exit(f"DEM not found: {dem_path}\nRun: python -m scripts.download_data --only dem")

    try:
        import whitebox
    except ImportError:
        sys.exit("whitebox not installed (it's in environment.yml).")

    work = PATHS["interim"]

    # 1 · DEM -> project CRS / resolution (meters), so snap/flow are in metres
    print("reprojecting DEM to", CRS, "...")
    ref = io_utils.make_reference_grid(dem_path)
    io_utils.write_raster(ref, work / "dem_utm.tif")

    # 2 · hydro-condition + flow routing
    wbt = whitebox.WhiteboxTools()
    wbt.set_working_dir(str(work))
    wbt.set_verbose_mode(False)
    print("filling depressions, flow direction + accumulation ...")
    wbt.fill_depressions("dem_utm.tif", "dem_filled.tif")
    wbt.d8_pointer("dem_filled.tif", "d8.tif")
    wbt.d8_flow_accumulation("dem_filled.tif", "facc.tif", out_type="cells")

    # 3 · pour point -> shapefile in the project CRS
    pp = gpd.GeoDataFrame(
        {"id": [1]}, geometry=[Point(args.lon, args.lat)], crs="EPSG:4326"
    ).to_crs(CRS)
    pp.to_file(work / "pour_point.shp")

    # 4 · snap to the stream, then delineate
    print(f"snapping pour point (<= {args.snap:.0f} m) and delineating ...")
    wbt.snap_pour_points("pour_point.shp", "facc.tif", "pp_snapped.shp", args.snap)
    wbt.watershed("d8.tif", "pp_snapped.shp", "watershed.tif")

    # 5 · polygonize the watershed raster
    with rasterio.open(work / "watershed.tif") as src:
        band = src.read(1)
        valid = band > 0
        geoms = [shape(g) for g, v in shapes(band, mask=valid, transform=src.transform)
                 if v > 0]
        dem_bounds = src.bounds
    if not geoms:
        sys.exit("Empty watershed — check the pour point or increase --snap.")
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=CRS).dissolve().reset_index(drop=True)

    out = PATHS["boundary"] / "allal_watershed.geojson"
    gdf.to_file(out, driver="GeoJSON")
    area = gdf.area.sum() / 1e6
    print(f"\nwatershed area: {area:.1f} km^2  ->  {out}")

    # 6 · edge check: did the basin hit the DEM border?
    minx, miny, maxx, maxy = gdf.total_bounds
    margin = 60.0  # ~2 cells
    touches = (minx <= dem_bounds.left + margin or miny <= dem_bounds.bottom + margin or
               maxx >= dem_bounds.right - margin or maxy >= dem_bounds.top - margin)
    if touches:
        print("\n!! WARNING: the watershed reaches the DEM edge — the download AOI "
              "(config aoi.bbox) is too small. Widen the bbox, re-run "
              "`python -m scripts.download_data --only dem`, then delineate again.")
    else:
        print("OK: watershed is fully inside the DEM extent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
