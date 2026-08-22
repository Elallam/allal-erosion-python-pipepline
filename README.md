# Allal El Fassi - Soil Erosion Modeling

A reproducible **Python** pipeline for RUSLE soil-erosion modeling and LMDI
climate-vs-land-cover attribution in the Allal El Fassi sub-watershed (Upper
Sebou, Middle Atlas, Morocco).
 <!-- **No ArcGIS required** — every step your working
log assigns to ArcGIS is done here with `rioxarray` + `numpy`. -->

---

<!--
## Why no ArcGIS?

ArcGIS is a GUI for non-programmers. You're a data scientist, so a raster is just
a georeferenced numpy array and RUSLE is just `R*K*LS*C*P` on five aligned arrays.
Scripting it gives you reproducibility, version control, and a methods section that
writes itself. The only thing ArcGIS does better is pretty final maps — use the
free **QGIS** for that, or `matplotlib` + `contextily` here.
-->

## Setup

```bash
mamba env create -f environment.yml     # or: conda env create -f environment.yml
conda activate erosion
python -m scripts.setup_check            # verifies config + that imports work
jupyter lab                              # work in notebooks/
```

Run modules/scripts from the **project root** so `from src.config import ...`
resolves (e.g. `python -m scripts.setup_check`, not `cd scripts && python ...`).

## Layout

```
allal-erosion/
├── environment.yml          conda/mamba spec (install from conda-forge!)
├── config/config.yaml       CRS, 30 m, epochs, RUSLE constants, FAO classes  <- edit here
├── data/
│   ├── boundary/            watershed polygon (shapefile/geojson)
│   ├── raw/                 downloads: dem, chirps, soilgrids, landsat, lulc  (gitignored)
│   ├── interim/             grid-aligned intermediates
│   └── processed/           factor rasters, A_2005/A_2024, attribution maps
├── src/
│   ├── config.py            loads config.yaml -> paths + constants
│   ├── io_utils.py          read/write/ALIGN/mask rasters  <- run every layer through this
│   ├── factors/             one module per RUSLE factor (R,K,LS,C,P)
│   ├── rusle.py             A = R*K*LS*C*P + FAO reclassification
│   └── attribution.py       LMDI decomposition + factorial + dominant-driver  <- the novelty
├── gee/                     your Earth Engine LULC script lives here
├── notebooks/               00..04, the runnable workflow
├── outputs/{figures,tables} publication assets
└── scripts/                 helpers (data download, setup check)
```

## Workflow

| Step | Module | Output |
|------|--------|--------|
| 0 | `scripts/setup_check.py` | env sanity |
| 1 | `gee/` -> download | Landsat composites, NDVI, LULC 2005/2024 |
| 2 | `src/io_utils.align_to_reference` | every layer on ONE 30 m / EPSG:32629 grid |
| 3 | `src/factors/*` | R, K, LS, C, P rasters (both epochs for R, C, P) |
| 4 | `src/rusle.compute_A` | A_2005, A_2024 |
| 5 | `src/attribution.decompose` | ΔA, dA_R, dA_C, dA_P (residual ≈ 0) |
| 6 | `src/attribution.dominant_driver` | six-category headline map |
| 7 | zonal summaries + `outputs/` | attribution tables, figures |

## The one rule that prevents 90% of bugs

Before multiplying any rasters, snap them all to a single master grid with
`io_utils.align_to_reference(layer, reference)`. Misaligned grids multiply without
error and silently produce garbage. Build the master grid once from the
watershed-clipped DEM (`io_utils.make_reference_grid`) and align everything to it.

> Constants in `config.yaml` (1.735, 0.1317, α=2, β=1, Moore & Burch exponents,
> FAO breaks).
