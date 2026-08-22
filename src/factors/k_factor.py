"""K - soil erodibility.  Source: SoilGrids / HWSD.  Method: EPIC/Williams
(Sharpley & Williams 1990), x0.1317 -> metric SI (config: rusle.K.metric_si_factor).
Watch divide-by-zero on near-pure-sand pixels."""
import numpy as np, xarray as xr
from src.config import RUSLE


def compute_K(sand, silt, clay, organic_carbon) -> xr.DataArray:
    """Texture fractions (%) + organic carbon (%) -> K (t ha h ha-1 MJ-1 mm-1).

    EPIC/Williams (Sharpley & Williams 1990):
        K_us = f_csand * f_clsi * f_orgc * f_hisand
        f_csand  = 0.2 + 0.3 * exp(-0.0256 * SAN * (1 - SIL/100))
        f_clsi   = ( SIL / (CLA + SIL) ) ^ 0.3
        f_orgc   = 1 - 0.25*C  / (C   + exp(3.72  - 2.95*C))
        f_hisand = 1 - 0.7*SN1 / (SN1 + exp(-5.51 + 22.9*SN1)),  SN1 = 1 - SAN/100
    then K = metric_si_factor * K_us.  Inputs must be percentages (SoilGrids OC
    is g/kg -> divide by 10 before calling).
    """
    san, sil, cla, c = sand, silt, clay, organic_carbon
    sn1 = 1.0 - san / 100.0

    f_csand = 0.2 + 0.3 * np.exp(-0.0256 * san * (1.0 - sil / 100.0))
    # divide-by-zero on pure-sand pixels (CLA+SIL == 0): mask -> NaN
    clsi = cla + sil
    f_clsi = (sil / clsi.where(clsi > 0)) ** 0.3
    f_orgc = 1.0 - (0.25 * c) / (c + np.exp(3.72 - 2.95 * c))
    f_hisand = 1.0 - (0.7 * sn1) / (sn1 + np.exp(-5.51 + 22.9 * sn1))

    K = RUSLE["K"]["metric_si_factor"] * f_csand * f_clsi * f_orgc * f_hisand
    K.name = "K_factor"
    return K
