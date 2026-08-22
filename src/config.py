"""
Central config access. Import this anywhere instead of hard-coding paths/constants.

    from src.config import CFG, PATHS
    print(CFG["crs"], PATHS["processed"])
"""
from __future__ import annotations
from pathlib import Path
import yaml

# project root = one level above /src
ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config" / "config.yaml"

with open(CONFIG_FILE, "r") as f:
    CFG = yaml.safe_load(f)

# resolve every relative path to an absolute Path, and make sure it exists
PATHS = {key: (ROOT / rel) for key, rel in CFG["paths"].items()}
for p in PATHS.values():
    p.mkdir(parents=True, exist_ok=True)

# convenience shortcuts
CRS = CFG["crs"]
RES = CFG["resolution"]
T0 = CFG["epochs"]["t0"]
T1 = CFG["epochs"]["t1"]
RUSLE = CFG["rusle"]
AOI_BBOX = CFG.get("aoi", {}).get("bbox")            # [W, S, E, N] in EPSG:4326
R_CLIMATOLOGY = CFG.get("r_climatology", {})         # {"t0": [y0, y1], "t1": [...]}

# annual time series (2005..2025). YEARS is the master list every per-year loop uses.
_TS = CFG.get("time_series", {})
TS_START = _TS.get("start", T0)
TS_END = _TS.get("end", T1)
YEARS = list(range(TS_START, TS_END + 1))
LANDSAT_GAP_YEAR = _TS.get("landsat_gap_year")       # e.g. 2012 (interpolate/hold)


if __name__ == "__main__":
    print(f"Project root : {ROOT}")
    print(f"CRS / res    : {CRS} @ {RES} m")
    print(f"Epochs       : {T0} -> {T1}")
    print("Paths:")
    for k, v in PATHS.items():
        print(f"  {k:10s} {v}")
