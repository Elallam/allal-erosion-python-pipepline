"""R - rainfall erosivity.  Source: CHIRPS.  Method: Modified Fournier Index ->
Arnoldus/Rango-Arnoldus, conversion factor 1.735 (config: rusle.R.mfi_to_R_factor).
Resample CHIRPS (~5.5 km) to 30 m with bilinear AFTER computing MFI."""
import xarray as xr
from src.config import RUSLE


def _stack_dim(da: xr.DataArray) -> str:
    """Return the non-spatial (month/band) dimension of a monthly stack."""
    spatial = {"y", "x", "lat", "lon", "latitude", "longitude"}
    others = [d for d in da.dims if d not in spatial]
    if len(others) != 1:
        raise ValueError(f"expected one stacking dim, found {others}")
    return others[0]


def compute_R(monthly_precip: xr.DataArray) -> xr.DataArray:
    """monthly_precip: 12-band stack (mm). Returns R (MJ mm ha-1 h-1 yr-1).

    MFI = sum_i(p_i^2) / P_annual ;  R = mfi_to_R_factor * MFI.
    Compute on the native CHIRPS grid, THEN align/resample to 30 m (bilinear)
    via io_utils.align_to_reference — never the other way round.
    """
    dim = _stack_dim(monthly_precip)
    if monthly_precip.sizes[dim] != 12:
        raise ValueError(f"need 12 monthly bands, got {monthly_precip.sizes[dim]}")

    factor = RUSLE["R"]["mfi_to_R_factor"]
    p_annual = monthly_precip.sum(dim=dim)
    mfi = (monthly_precip ** 2).sum(dim=dim) / p_annual   # NaN where P_annual == 0
    R = factor * mfi
    R.name = "R_factor"
    return R
