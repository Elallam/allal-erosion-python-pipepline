"""
Download the ANNUAL time-series inputs (2005-2025) for the Article-1 RUSLE
trajectory, straight into data/raw/ via the Earth Engine Python API.

    python -m scripts.download_timeseries                  # everything, all years
    python -m scripts.download_timeseries --only ndvi      # one layer family
    python -m scripts.download_timeseries --years 2005 2006 2007
    python -m scripts.download_timeseries --overwrite       # ignore existing files

Per year it produces:
  chirps/chirps_monthly_{year}.tif   12-band monthly totals (that year)  -> R
  landsat/ndvi_{year}.tif            annual median NDVI                   -> C
  lulc/lulc_{year}.tif               Random-Forest land cover (6 classes) -> P

Design choices (locked with the user):
  * R uses the ACTUAL year's CHIRPS (not a climatology) -> real inter-annual R.
  * NDVI/LULC sensor: Landsat-5 TM (<=2011), Landsat-8/9 OLI (>=2013).
  * 2012 is a Landsat gap: NDVI is INTERPOLATED (mean of 2011 & 2013) and LULC is
    HELD from 2011 (see _fill_gap_year). No EE download is attempted for 2012.
  * LULC training is auto-seeded from MODIS MCD12Q1 (IGBP) -> 6 classes, so no
    manual points; per-year 70/30 accuracy is logged to outputs/tables.

Resumable: existing output files are skipped unless --overwrite.
Auth once: `earthengine authenticate`; set EE_PROJECT (e.g. bircool2-c6a44).
"""
from __future__ import annotations

import argparse
import os
import sys
import csv

import geemap

from src.config import PATHS, YEARS, LANDSAT_GAP_YEAR
# reuse the tested EE image builders / AOI / export helper
from scripts.download_data import (
    resolve_bbox, chirps_monthly, landsat_ndvi, export,
)

LAYERS = ["chirps", "ndvi", "lulc"]

# ---- LULC (Random Forest) — Python port of gee/article1_lulc_classification.js
CLASS_PROP = "class"
N_TREES = 150
POINTS_PER_CLASS = 400
TRAIN_FRACTION = 0.7
PREDICTORS = ["blue", "green", "red", "nir", "swir1", "swir2",
              "ndvi", "ndwi", "elevation", "slope"]
# MODIS MCD12Q1 IGBP (1..17) -> our 6 classes (1 forest 2 shrub/range 3 crop
# 4 bare 5 water 6 built). forests->1, shrub/savanna/grass/wetland->2,
# crop(12,14)->3, urban(13)->6, snow(15)/barren(16)->4, water(17)->5.
IGBP_FROM = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
IGBP_TO = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 6, 3, 4, 4, 5]


def _mask_lulc(img):
    """Cloud/cirrus/cloud/shadow mask (QA_PIXEL bits 1-4) — matches the JS script."""
    qa = img.select("QA_PIXEL")
    clear = (qa.bitwiseAnd(1 << 1).eq(0)
             .And(qa.bitwiseAnd(1 << 2).eq(0))
             .And(qa.bitwiseAnd(1 << 3).eq(0))
             .And(qa.bitwiseAnd(1 << 4).eq(0)))
    return img.updateMask(clear)


def _harmonise(img, sensor):
    if sensor == "TM":
        mp = {"SR_B1": "blue", "SR_B2": "green", "SR_B3": "red",
              "SR_B4": "nir", "SR_B5": "swir1", "SR_B7": "swir2"}
    else:
        mp = {"SR_B2": "blue", "SR_B3": "green", "SR_B4": "red",
              "SR_B5": "nir", "SR_B6": "swir1", "SR_B7": "swir2"}
    frm = list(mp.keys())
    sr = img.select(frm, [mp[k] for k in frm]).multiply(0.0000275).add(-0.2)
    return sr.copyProperties(img, ["system:time_start"])


def _terrain(ee):
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().rename("elevation")
    return dem, ee.Terrain.slope(dem).rename("slope")


def _composite(ee, region, year, dem, slope):
    start, end = f"{year}-01-01", f"{year}-12-31"
    if year <= 2011:
        col = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2"); sensor = "TM"
    else:
        col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
               .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))); sensor = "OLI"
    sr = (col.filterDate(start, end).filterBounds(region)
          .map(_mask_lulc).map(lambda im: _harmonise(im, sensor)).median())
    ndvi = sr.normalizedDifference(["nir", "red"]).rename("ndvi")
    ndwi = sr.normalizedDifference(["green", "nir"]).rename("ndwi")
    return sr.addBands([ndvi, ndwi, dem, slope]).select(PREDICTORS).clip(region)


def lulc_rf(ee, region, year, dem, slope):
    """Random-Forest LULC for `year`; returns (classified byte image, samples)."""
    img = _composite(ee, region, year, dem, slope)
    ly = min(year, 2023)                       # MODIS availability cap (seeds only)
    labels = (ee.ImageCollection("MODIS/061/MCD12Q1")
              .filterDate(f"{ly}-01-01", f"{ly}-12-31").first()
              .select("LC_Type1").remap(IGBP_FROM, IGBP_TO)
              .rename(CLASS_PROP).clip(region))
    samples = (img.addBands(labels).stratifiedSample(
        numPoints=POINTS_PER_CLASS, classBand=CLASS_PROP, region=region,
        scale=30, seed=42, geometries=False, tileScale=8).randomColumn("rnd", 42))
    train = samples.filter(ee.Filter.lt("rnd", TRAIN_FRACTION))
    clf = ee.Classifier.smileRandomForest(N_TREES).train(
        features=train, classProperty=CLASS_PROP, inputProperties=PREDICTORS)
    lulc = img.classify(clf).rename("lulc").toByte().clip(region)
    return lulc, samples, clf


def _accuracy(ee, samples, clf):
    """70/30 hold-out overall accuracy & kappa (best-effort; None on failure)."""
    try:
        valid = samples.filter(ee.Filter.gte("rnd", TRAIN_FRACTION))
        cm = valid.classify(clf).errorMatrix(CLASS_PROP, "classification")
        return round(cm.accuracy().getInfo(), 3), round(cm.kappa().getInfo(), 3)
    except Exception as e:  # noqa: BLE001
        print(f"    (accuracy skipped: {e})")
        return None, None


def _fill_gap_year(ee):
    """NDVI(gap) = mean(gap-1, gap+1); LULC(gap) = copy(gap-1). Local raster ops."""
    gap = LANDSAT_GAP_YEAR
    if gap is None:
        return
    import rioxarray  # noqa: F401
    from src import io_utils
    nd = PATHS["raw"] / "landsat"
    n_prev, n_next, n_gap = nd / f"ndvi_{gap-1}.tif", nd / f"ndvi_{gap+1}.tif", nd / f"ndvi_{gap}.tif"
    if n_prev.exists() and n_next.exists() and not n_gap.exists():
        a = io_utils.read_raster(n_prev); b = io_utils.read_raster(n_next)
        io_utils.write_raster((a + b) / 2.0, n_gap)
        print(f"  ndvi_{gap} = mean(ndvi_{gap-1}, ndvi_{gap+1})  [Landsat gap]")
    ld = PATHS["raw"] / "lulc"
    l_prev, l_gap = ld / f"lulc_{gap-1}.tif", ld / f"lulc_{gap}.tif"
    if l_prev.exists() and not l_gap.exists():
        import shutil
        shutil.copyfile(l_prev, l_gap)
        print(f"  lulc_{gap} = copy(lulc_{gap-1})  [Landsat gap, held]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=LAYERS, default=LAYERS)
    ap.add_argument("--years", nargs="+", type=int, default=None,
                    help="subset of years (default: all in config)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    try:
        import ee
    except ImportError:
        sys.exit("earthengine-api not installed.")
    try:
        ee.Initialize(project=os.environ.get("EE_PROJECT"))
    except Exception as e:  # noqa: BLE001
        sys.exit(f"ee.Initialize failed ({e}). Run `earthengine authenticate` "
                 "and set EE_PROJECT.")

    w, s, e, n = resolve_bbox()
    region = ee.Geometry.Rectangle([w, s, e, n])
    years = args.years or YEARS
    dem, slope = _terrain(ee)

    def _out(sub, name):
        d = PATHS["raw"] / sub; d.mkdir(parents=True, exist_ok=True)
        return d / f"{name}.tif"

    def _skip(path):
        if path.exists() and not args.overwrite:
            print(f"  skip (exists): {path.name}"); return True
        return False

    acc_rows = []
    for year in years:
        gap = (year == LANDSAT_GAP_YEAR)
        print(f"\n=== {year} ===" + ("  [Landsat gap: filled locally afterwards]" if gap else ""))

        if "chirps" in args.only:  # R input — annual, always available
            out = _out("chirps", f"chirps_monthly_{year}")
            if not _skip(out):
                geemap.download_ee_image(chirps_monthly(ee, region, year, year),
                                         filename=str(out), region=region,
                                         scale=5566, crs="EPSG:4326")
                print(f"  -> {out.name}")

        if "ndvi" in args.only and not gap:
            out = _out("landsat", f"ndvi_{year}")
            if not _skip(out):
                geemap.download_ee_image(landsat_ndvi(ee, region, year),
                                         filename=str(out), region=region,
                                         scale=30, crs="EPSG:4326")
                print(f"  -> {out.name}")

        if "lulc" in args.only and not gap:
            out = _out("lulc", f"lulc_{year}")
            if not _skip(out):
                lulc, samples, clf = lulc_rf(ee, region, year, dem, slope)
                oa, kappa = _accuracy(ee, samples, clf)
                print(f"  LULC {year}: OA={oa} kappa={kappa}")
                acc_rows.append({"year": year, "overall_accuracy": oa, "kappa": kappa})
                # small tiles: each getPixels request re-runs the RF classifier, so
                # large tiles hit EE's per-request "User memory limit exceeded". A
                # small max_tile_dim keeps every tile under the limit.
                geemap.download_ee_image(lulc, filename=str(out), region=region,
                                         scale=30, crs="EPSG:4326", max_tile_dim=800)
                print(f"  -> {out.name}")

    _fill_gap_year(ee)

    if acc_rows:
        tbl = PATHS["tables"] / "lulc_accuracy.csv"
        write_header = not tbl.exists()
        with open(tbl, "a", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=["year", "overall_accuracy", "kappa"])
            if write_header:
                wcsv.writeheader()
            wcsv.writerows(acc_rows)
        print(f"\nLULC accuracy -> {tbl}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
