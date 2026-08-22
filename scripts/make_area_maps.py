"""Render 'real' maps of the study area: satellite context, terrain hillshade,
and the RUSLE soil-loss map draped over that terrain.

Run from the project root:  python -m scripts.make_area_maps
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
import geopandas as gpd
import rioxarray as rxr

try:
    import contextily as cx
    HAVE_CX = True
except Exception:
    HAVE_CX = False

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "outputs" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

WEBM = "EPSG:3857"


def _add_basemap(ax, source, label):
    if not HAVE_CX:
        ax.set_facecolor("#d9d9d9")
        ax.text(0.5, 0.5, "(no internet: basemap tiles unavailable)",
                ha="center", va="center", transform=ax.transAxes)
        return
    try:
        cx.add_basemap(ax, source=source, attribution_size=5)
    except Exception as e:
        ax.set_facecolor("#d9d9d9")
        ax.text(0.5, 0.02, f"basemap fetch failed: {e}", fontsize=6,
                ha="center", va="bottom", transform=ax.transAxes)


def context_map(bnd):
    """Watershed outline on a real satellite basemap + a locator inset."""
    b3857 = bnd.to_crs(WEBM)
    fig, ax = plt.subplots(figsize=(9, 9))
    b3857.boundary.plot(ax=ax, edgecolor="yellow", linewidth=2.2)
    b3857.plot(ax=ax, facecolor="none")
    # pad the view a bit around the watershed
    minx, miny, maxx, maxy = b3857.total_bounds
    padx, pady = (maxx - minx) * 0.12, (maxy - miny) * 0.12
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)
    _add_basemap(ax, cx.providers.Esri.WorldImagery if HAVE_CX else None, "sat")
    ax.set_title("Allal El Fassi sub-watershed — satellite context (Esri WorldImagery)")
    ax.set_axis_off()

    # locator inset: where in Morocco
    axin = fig.add_axes([0.66, 0.66, 0.28, 0.28])
    cen = bnd.to_crs(4326).geometry.centroid.iloc[0]
    axin.plot(cen.x, cen.y, "*", color="red", markersize=14)
    axin.set_xlim(-13.5, -1.0)
    axin.set_ylim(27.5, 36.0)
    axin.set_xticks([]); axin.set_yticks([])
    axin.set_title("Morocco", fontsize=8)
    for s in axin.spines.values():
        s.set_linewidth(0.8)

    out = FIGDIR / "area_satellite_context.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def _hillshade(dem, dx=30, dy=30, vert=1.0):
    ls = LightSource(azdeg=315, altdeg=45)
    return ls.hillshade(dem, vert_exag=vert, dx=dx, dy=dy)


def terrain_map(bnd):
    """Real terrain: elevation colour blended with a hillshade."""
    dem = rxr.open_rasterio(ROOT / "data/interim/dem.tif", masked=True).squeeze()
    z = dem.values.astype("float32")
    extent = [float(dem.x.min()), float(dem.x.max()),
              float(dem.y.min()), float(dem.y.max())]

    ls = LightSource(azdeg=315, altdeg=45)
    znan = np.where(np.isfinite(z), z, np.nan)
    rgb = ls.shade(np.nan_to_num(znan, nan=np.nanmin(znan)),
                   cmap=plt.cm.terrain, blend_mode="soft",
                   vert_exag=1.5, dx=30, dy=30,
                   vmin=np.nanmin(znan), vmax=np.nanmax(znan))
    fig, ax = plt.subplots(figsize=(9, 8.5))
    ax.imshow(rgb, extent=extent, origin="upper")
    bnd.boundary.plot(ax=ax, edgecolor="black", linewidth=1.6)
    sm = plt.cm.ScalarMappable(cmap=plt.cm.terrain,
                               norm=plt.Normalize(np.nanmin(znan), np.nanmax(znan)))
    cb = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("Elevation (m)")
    ax.set_title("Terrain — SRTM/Copernicus DEM with hillshade")
    ax.set_xlabel("Easting (m, UTM 29N)"); ax.set_ylabel("Northing (m)")
    out = FIGDIR / "area_terrain_hillshade.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def erosion_over_terrain(bnd, year=2024):
    """Soil loss (t/ha/yr) draped, semi-transparent, over the hillshade."""
    dem = rxr.open_rasterio(ROOT / "data/interim/dem.tif", masked=True).squeeze()
    A = rxr.open_rasterio(ROOT / f"data/processed/A_{year}.tif", masked=True).squeeze()
    A = A.rio.reproject_match(dem)
    z = dem.values.astype("float32")
    a = A.values.astype("float32")
    extent = [float(dem.x.min()), float(dem.x.max()),
              float(dem.y.min()), float(dem.y.max())]

    hs = _hillshade(np.nan_to_num(z, nan=np.nanmin(z)))
    fig, ax = plt.subplots(figsize=(9, 8.5))
    ax.imshow(hs, extent=extent, origin="upper", cmap="gray")
    amask = np.ma.masked_invalid(a)
    im = ax.imshow(amask, extent=extent, origin="upper", cmap="YlOrRd",
                   alpha=0.6, vmin=0, vmax=np.nanpercentile(a, 98))
    bnd.boundary.plot(ax=ax, edgecolor="black", linewidth=1.4)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("Soil loss A (t ha$^{-1}$ yr$^{-1}$)")
    ax.set_title(f"RUSLE annual soil loss {year}, draped over terrain")
    ax.set_xlabel("Easting (m, UTM 29N)"); ax.set_ylabel("Northing (m)")
    out = FIGDIR / f"area_soil_loss_{year}_over_terrain.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    bnd = gpd.read_file(ROOT / "data/boundary/allal_watershed.geojson")
    outs = [context_map(bnd), terrain_map(bnd), erosion_over_terrain(bnd, 2024)]
    print("wrote:")
    for o in outs:
        print("  ", o.relative_to(ROOT))


if __name__ == "__main__":
    main()
