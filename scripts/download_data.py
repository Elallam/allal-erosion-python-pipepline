"""
Download every RUSLE input straight into data/raw/ via Google Earth Engine.

    python -m scripts.download_data                # all layers
    python -m scripts.download_data --only dem chirps
    python -m scripts.download_data --to-drive     # large AOI -> export to Drive

Sources (all in EE, so one auth and one CRS path):
  dem/        Copernicus GLO-30                 -> LS         (time-invariant)
  soilgrids/  ISRIC SoilGrids 250 m v2.0        -> K          (time-invariant)
  chirps/     CHIRPS 2.0 monthly climatology    -> R          (per epoch)
  landsat/    Landsat C2 L2 annual NDVI         -> C          (per epoch)
LULC for P is NOT here — that comes from your own GEE Random-Forest script
(see gee/), because no global product covers 2005.

AOI: data/boundary/* if present (its bounding box), else config `aoi.bbox`.
The pipeline masks to the exact watershed later, so a bbox export is fine.

Auth once:  `earthengine authenticate`  (and set EE_PROJECT to your Cloud project).
SoilGrids organic carbon (soc) is dg/kg here; convert to % before compute_K.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from src.config import AOI_BBOX, R_CLIMATOLOGY, T0, T1, PATHS

LAYERS = ["dem", "soilgrids", "chirps", "landsat"]


# --------------------------------------------------------------------------- #
# AOI
# --------------------------------------------------------------------------- #
def resolve_bbox() -> list[float]:
    """[W, S, E, N] in EPSG:4326 — from a boundary file if present, else config."""
    boundary_dir = PATHS["boundary"]
    files = [p for p in boundary_dir.glob("*")
             if p.suffix.lower() in (".shp", ".geojson", ".json", ".gpkg")]
    if files:
        import geopandas as gpd
        gdf = gpd.read_file(files[0]).to_crs("EPSG:4326")
        w, s, e, n = gdf.total_bounds
        print(f"AOI from boundary file {files[0].name}: [{w:.3f},{s:.3f},{e:.3f},{n:.3f}]")
        return [float(w), float(s), float(e), float(n)]
    if not AOI_BBOX:
        sys.exit("No boundary file and no aoi.bbox in config — set one.")
    print(f"AOI from config bbox: {AOI_BBOX}  (no boundary file found)")
    return list(AOI_BBOX)


# --------------------------------------------------------------------------- #
# EE images
# --------------------------------------------------------------------------- #
def dem_image(ee, region):
    """Copernicus GLO-30 elevation, mosaicked over the AOI."""
    col = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    return col.mosaic().rename("elevation").clip(region)


def soilgrids_image(ee, region):
    """Sand/silt/clay (g/kg) + SOC (dg/kg), 0-5 cm & 5-15 cm means."""
    props = {"sand": "sand", "silt": "silt", "clay": "clay", "soc": "soc"}
    bands = []
    for short, asset in props.items():
        img = ee.Image(f"projects/soilgrids-isric/{asset}_mean")
        for depth in ("0-5cm", "5-15cm"):
            b = f"{asset}_{depth}_mean"
            bands.append(img.select(b).rename(f"{short}_{depth}"))
    return ee.Image.cat(bands).clip(region)


def chirps_monthly(ee, region, y0, y1):
    """12-band image: mean monthly rainfall total (mm) over years [y0, y1]."""
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    years = ee.List.sequence(y0, y1)

    def per_month(m):
        m = ee.Number(m)

        def per_year(y):
            start = ee.Date.fromYMD(ee.Number(y), m, 1)
            return chirps.filterDate(start, start.advance(1, "month")).sum()

        monthly = ee.ImageCollection(years.map(per_year)).mean()
        return monthly.rename(ee.String("m").cat(m.int().format("%02d")))

    months = ee.List.sequence(1, 12).map(per_month)
    return ee.ImageCollection(months).toBands().clip(region)


def _mask_l2(img):
    """Cloud/shadow mask from QA_PIXEL (bits 3=cloud, 4=shadow)."""
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
    return img.updateMask(clear)


def landsat_ndvi(ee, region, year):
    """Annual median NDVI for `year` from the right Landsat sensor(s)."""
    start, end = f"{year}-01-01", f"{year}-12-31"
    if year <= 2011:                       # Landsat 5 TM
        col = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2")
        nir, red = "SR_B4", "SR_B3"
    else:                                  # Landsat 8 + 9 OLI
        col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
               .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")))
        nir, red = "SR_B5", "SR_B4"

    def scale_ndvi(img):
        sr = img.select([nir, red]).multiply(0.0000275).add(-0.2)   # SR scaling
        ndvi = sr.normalizedDifference([nir, red]).rename("NDVI")
        return ndvi

    masked = col.filterDate(start, end).filterBounds(region).map(_mask_l2)
    return masked.map(scale_ndvi).median().rename("NDVI").clip(region)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export(ee, image, name, region, scale, to_drive):
    out_subdir, fname = name.split("/", 1)
    if to_drive:
        task = ee.batch.Export.image.toDrive(
            image=image, description=fname, folder="allal_erosion_raw",
            fileNamePrefix=fname, region=region, scale=scale,
            crs="EPSG:4326", maxPixels=1e13,
        )
        task.start()
        print(f"  -> Drive task started: {fname} (folder allal_erosion_raw)")
    else:
        import geemap
        dest = PATHS["raw"] / out_subdir
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / f"{fname}.tif"
        # geedim-backed: tiles large images, so we never hit the 50 MB
        # getDownloadURL cap regardless of AOI size.
        geemap.download_ee_image(
            image, filename=str(out), region=region, scale=scale, crs="EPSG:4326"
        )
        print(f"  -> {out}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=LAYERS, default=LAYERS,
                    help="subset of layers to download")
    ap.add_argument("--to-drive", action="store_true",
                    help="Export.image.toDrive instead of local download "
                         "(use when the AOI is too big for getDownloadURL)")
    ap.add_argument("--scale", type=int, default=None,
                    help="export resolution (m); defaults per layer")
    args = ap.parse_args(argv)

    try:
        import ee
    except ImportError:
        sys.exit("earthengine-api not installed (it's in environment.yml).")

    project = os.environ.get("EE_PROJECT")
    try:
        ee.Initialize(project=project)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"ee.Initialize failed ({e}).\n"
                 "Run `earthengine authenticate` and set EE_PROJECT to your "
                 "Google Cloud project id.")

    w, s, e, n = resolve_bbox()
    region = ee.Geometry.Rectangle([w, s, e, n])

    c0 = R_CLIMATOLOGY.get("t0", [T0, T0])
    c1 = R_CLIMATOLOGY.get("t1", [T1, T1])

    jobs = []
    if "dem" in args.only:
        jobs.append(("dem/dem_glo30", dem_image(ee, region), args.scale or 30))
    if "soilgrids" in args.only:
        jobs.append(("soilgrids/soilgrids", soilgrids_image(ee, region),
                     args.scale or 250))
    if "chirps" in args.only:
        jobs.append((f"chirps/chirps_monthly_{T0}",
                     chirps_monthly(ee, region, c0[0], c0[1]), args.scale or 5566))
        jobs.append((f"chirps/chirps_monthly_{T1}",
                     chirps_monthly(ee, region, c1[0], c1[1]), args.scale or 5566))
    if "landsat" in args.only:
        jobs.append((f"landsat/ndvi_{T0}", landsat_ndvi(ee, region, T0),
                     args.scale or 30))
        jobs.append((f"landsat/ndvi_{T1}", landsat_ndvi(ee, region, T1),
                     args.scale or 30))

    print(f"\nDownloading {len(jobs)} layer(s) "
          f"{'to Google Drive' if args.to_drive else 'to data/raw/'}:")
    for name, image, scale in jobs:
        print(f"- {name}  @ {scale} m")
        export(ee, image, name, region, scale, args.to_drive)

    print("\nDone." + ("  Check the Earth Engine Tasks tab / your Drive."
                        if args.to_drive else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
