# Google Earth Engine assets

## LULC classification → P factor

`article1_lulc_classification.js` (this folder) does the Random-Forest land-cover
classification: Landsat-5 → 8/9 harmonised SR composites for 2005/2024, cloud
masking, terrain predictors, a 70/30 accuracy assessment (confusion matrix,
overall accuracy, kappa), and exports `lulc_2005`/`lulc_2024`.

**One manual step:** supply training data. Either upload a labelled
`FeatureCollection` per epoch (each feature with an integer `class` property) and
set the `TRAINING` asset ids, or draw geometry imports per class and uncomment
`buildTrainingFromGeometries()`. The class **codes** in the script must match
`P_LOOKUP` in `notebooks/02_factors.ipynb`.

Workflow: run in the GEE Code Editor -> check accuracy -> Export to Google Drive
-> download the GeoTIFFs into `data/raw/lulc/`. From there everything is Python
(no ArcGIS).

## Downloading the other inputs (DEM, SoilGrids, CHIRPS, NDVI)

`download_inputs.js` (this folder) exports DEM (Copernicus GLO-30), SoilGrids
(K), CHIRPS monthly climatology (R), and Landsat NDVI (C) for both epochs —
paste it into the Code Editor, set the AOI, and Run. Or do the same from Python
without leaving the terminal:

    python -m scripts.download_data            # downloads into data/raw/
    python -m scripts.download_data --to-drive # for a large AOI

Both read the AOI from `data/boundary/` if present, else `config aoi.bbox`.
LULC for the P factor stays in your own RF script above — no global product
covers 2005.
