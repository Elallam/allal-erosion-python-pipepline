"""
Environment sanity check. Run from the project root:

    python -m scripts.setup_check

Confirms the geospatial stack imported and the config loaded correctly.
"""
from __future__ import annotations
import importlib
import sys

REQUIRED = [
    "numpy", "pandas", "xarray", "rioxarray", "rasterio",
    "geopandas", "shapely", "pyproj", "yaml", "matplotlib",
]
OPTIONAL = ["richdem", "whitebox", "pysheds", "ee", "geemap", "contextily", "sklearn"]


def check(mods, label):
    ok = True
    print(f"\n{label}:")
    for m in mods:
        try:
            mod = importlib.import_module(m)
            ver = getattr(mod, "__version__", "?")
            print(f"  ok   {m:14s} {ver}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  MISS {m:14s} ({e.__class__.__name__})")
    return ok


def main() -> int:
    core_ok = check(REQUIRED, "Required")
    check(OPTIONAL, "Optional")

    print("\nConfig:")
    try:
        from src.config import CRS, RES, T0, T1, PATHS
        print(f"  ok   CRS={CRS}  res={RES} m  epochs {T0}->{T1}")
        print(f"  ok   {len(PATHS)} project paths resolved & created")
    except Exception as e:  # noqa: BLE001
        core_ok = False
        print(f"  FAIL config import: {e}")

    print("\n" + ("All core checks passed." if core_ok
                   else "Some core checks FAILED — fix the env before proceeding."))
    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
