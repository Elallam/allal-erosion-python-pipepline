# Article 1 — Methods & Results (draft)

*Spatially-explicit RUSLE soil-erosion assessment, annual trajectory and LMDI
attribution (2005–2025), Allal El Fassi sub-watershed, Upper Sebou, Middle Atlas,
Morocco.*

> Working draft generated from the reproducible pipeline (`notebooks/00–04`,
> `src/`). All numbers are watershed-clipped basin values. Replace citations
> marked *(ref)* with your bibliography; verify every constant against the source.

---

## 2. Materials and Methods

### 2.1 Study area

The study area is the Allal El Fassi sub-watershed of the Upper Sebou basin
(Middle Atlas, Morocco), draining to the Allal El Fassi dam (outlet
−4.6772° E, 33.9314° N). The catchment was delineated from the Copernicus
GLO-30 DEM (fill → D8 flow pointer → flow accumulation → pour-point snapping →
watershed extraction; WhiteboxTools) and covers **4,777 km²** (single contiguous
polygon, stable to <0.1 % across DEM extents). *(Note: earlier literature cites
~5,400 km² for a different gauge/pour point; our value is internally consistent
with the modelled outlet.)*

### 2.2 Overall workflow and spatial framework

Soil loss was estimated with the Revised Universal Soil Loss Equation (RUSLE):

$$A = R \cdot K \cdot LS \cdot C \cdot P \quad [\text{t ha}^{-1}\,\text{yr}^{-1}]$$

All input layers were reprojected and resampled onto a single master grid —
**EPSG:32629 (WGS 84 / UTM 29N), 30 m** — defined by the watershed-clipped DEM.
Continuous layers used bilinear resampling; the categorical land-cover layer
used nearest-neighbour. Every layer was masked to the watershed polygon prior to
the factor multiplication so that all reported statistics are basin-internal.

Rather than a single before/after comparison, soil loss was reconstructed as an
**annual time series for every year 2005–2025 (21 years)**. *K* and *LS* are
time-invariant (soil and terrain); *R*, *C* and *P* were computed for each year
from that year's rainfall, vegetation and land cover. This yields an annual
soil-loss surface *A(year)* whose trajectory is analysed for trend (§2.6) and
whose inter-annual change is attributed to drivers by a chained LMDI (§2.5).

### 2.3 RUSLE factors

**R — rainfall erosivity** (MJ mm ha⁻¹ h⁻¹ yr⁻¹). Derived from CHIRPS monthly
precipitation via the Modified Fournier Index and the Arnoldus/Rango–Arnoldus
linear conversion *(ref)*:

$$MFI = \frac{\sum_{i=1}^{12} p_i^2}{P_{\text{annual}}}, \qquad R = 1.735 \cdot MFI$$

R was computed **for each individual year** from that year's twelve monthly
CHIRPS totals (real inter-annual erosivity), on the native CHIRPS grid, then
resampled to 30 m. A 3-year moving average is used only for plotting the R
trajectory, never in the model.

**K — soil erodibility** (t ha h ha⁻¹ MJ⁻¹ mm⁻¹). EPIC/Williams formulation
(Sharpley & Williams, 1990) from SoilGrids sand, silt, clay and soil organic
carbon, thickness-weighted over 0–15 cm (0–5 and 5–15 cm horizons), converted to
metric SI (×0.1317):

$$K_{US} = f_{csand}\,f_{cl\text{-}si}\,f_{orgc}\,f_{hisand}, \qquad K = 0.1317\,K_{US}$$

with the standard sub-terms in sand, silt/clay ratio, organic-carbon and
high-sand fractions.

**LS — slope length and steepness** (dimensionless). Moore & Burch (1986),
using D8 flow accumulation ($A_s$) and slope from the conditioned DEM
(depression-filled; computed with `richdem`):

$$LS = \left(\frac{A_s \cdot c}{22.13}\right)^{0.4}\left(\frac{\sin\theta}{0.0896}\right)^{1.3}$$

where $c$ = 30 m cell size and $\theta$ is slope in radians.

**C — cover management** (dimensionless, [0,1]). Van der Knijff et al. (2000)
NDVI model, with **annual-median** NDVI per year from Landsat surface reflectance
(Landsat-5 TM for 2005–2011; Landsat-8/9 OLI for 2013–2025; Google Earth Engine):

$$C = \exp\!\left(-\alpha\,\frac{NDVI}{\beta - NDVI}\right), \quad \alpha = 2,\ \beta = 1$$

NDVI was clamped below 1 and the result clamped to [0,1] so that negative-NDVI
pixels (water, bare rock) cannot inflate soil loss. **2012** falls in the
Landsat-5/8 gap (no clean sensor); its NDVI was linearly interpolated from 2011
and 2013.

**P — support practice** (dimensionless). A two-tier model. Non-cropland classes
were assigned P = 1 (no documented practice). For cropland, P was assigned by
slope class following the land-use × slope table of Wischmeier & Smith (1978),
so that gentle cultivated land (assumed contour/terrace practice) receives a
lower P than steep cropland:

| Slope (%) | ≤5 | 5–10 | 10–20 | 20–30 | 30–50 | >50 |
|---|---|---|---|---|---|---|
| P | 0.10 | 0.12 | 0.14 | 0.19 | 0.25 | 0.33 |

Slope (%) was computed once from the master-grid DEM; P was then evaluated **for
each year** from that year's land-cover map (so P varies through time only where
cropland extent changes).

### 2.4 Land-cover classification

Land cover was mapped **for every year** by supervised Random Forest (150 trees)
on harmonised, cloud-masked annual Landsat surface-reflectance composites
(Landsat-5 TM ≤2011; Landsat-8/9 OLI ≥2013), using ten predictors: six spectral
bands (blue, green, red, NIR, SWIR1, SWIR2), NDVI, NDWI, elevation and slope. Six
classes were mapped: (1) forest, (2) shrubland/rangeland, (3) cropland,
(4) bare/rock, (5) water, (6) built-up. To ensure a reproducible label scheme
consistent across all years, training points were drawn automatically by
stratified sampling (400 points per class) from the MODIS MCD12Q1 (IGBP, 500 m)
product remapped to the six classes, then used to train the 30 m Landsat
classifier. Accuracy was assessed each year on a 70/30 hold-out split (overall
accuracy ≈ 0.78–0.84, κ ≈ 0.73–0.81; full per-year table in
`outputs/tables/lulc_accuracy.csv`). The **2012** Landsat gap has no classifiable
composite, so its land cover was held from 2011.

*Caveat to state in the paper:* because training labels are seeded from MODIS,
the reported accuracy reflects agreement with MODIS rather than independent
ground truth; the water class is under-detected (the reservoir is
misclassified), which is immaterial to erosion (water P = 1, C ≈ low).

### 2.5 LMDI attribution of change

Because RUSLE is multiplicative, the change in soil loss decomposes **exactly**
into additive per-factor contributions via the Logarithmic Mean Divisia Index
(LMDI). With *K* and *LS* time-invariant:

$$\Delta A = A_{t_1} - A_{t_0} = \Delta A_R + \Delta A_C + \Delta A_P$$
$$\Delta A_X = L(A_{t_1}, A_{t_0}) \cdot \ln\!\frac{X_{t_1}}{X_{t_0}}, \qquad
L(a,b) = \frac{a-b}{\ln a - \ln b},\ \ L(a,a)=a$$

Contributions were grouped into a **climate** driver ($\Delta A_R$) and a
**land-cover** driver ($\Delta A_C + \Delta A_P$). The decomposition residual
$\Delta A - (\Delta A_R + \Delta A_C + \Delta A_P)$ was retained as a quality
check.

The decomposition was applied in two ways. (i) A **whole-period** decomposition
between the endpoints (2005 vs 2025) gives the net driver split and, per pixel, a
dominant-driver category (climate vs land-cover vs mixed, each intensifying or
recovering; "mixed" = the two drivers within 10 % of each other in magnitude).
(ii) A **chained annual** decomposition was applied to every consecutive year
pair; because each step is exact and the per-step $\Delta A$ telescopes to the
whole-period change, the summed step contributions
$\sum_t \Delta A_{X,t}$ give a rigorous driver *trajectory* across 2005–2025.
Final soil loss was reclassified into FAO severity classes (breaks 0, 5, 10, 20,
50 t ha⁻¹ yr⁻¹).

### 2.6 Trend analysis

The per-pixel soil-loss trajectory was tested for monotonic trend with the
non-parametric **Mann–Kendall** test (tie-corrected variance, normal
approximation) and the trend magnitude estimated by the **Theil–Sen** slope
(median of pairwise slopes, t ha⁻¹ yr⁻¹ per year). Pixels were mapped as
significantly increasing / decreasing / no-trend at *p* < 0.05.

### 2.7 Data sources

| Factor / layer | Source | Native resolution |
|---|---|---|
| DEM (LS, watershed, slope) | Copernicus GLO-30 | 30 m |
| Soil texture & SOC (K) | SoilGrids (0–5, 5–15 cm) | 250 m |
| Rainfall (R) | CHIRPS monthly | ~5.5 km |
| NDVI (C) | Landsat-5 TM / 8–9 OLI (GEE) | 30 m |
| Land cover (P) | Random Forest on Landsat (MODIS-seeded) | 30 m |

---

## 3. Results

### 3.1 Annual soil-loss trajectory

Basin-mean soil loss varied strongly from year to year, from **6.6
t ha⁻¹ yr⁻¹ (2017)** to **17.2 t ha⁻¹ yr⁻¹ (2006)**, with a 21-year mean of
**10.9 t ha⁻¹ yr⁻¹** and a coefficient of variation of **28 %**. This
inter-annual variability closely tracks rainfall erosivity (basin-mean
*A* vs *R* correlation **r = 0.94**; §3.2), confirming that year-to-year erosion
is climate-paced.

Beneath this variability, the catchment shows a **statistically significant
declining trend**. The basin-mean series has a Theil–Sen slope of
**−0.27 t ha⁻¹ yr⁻¹ per year** (Mann–Kendall **p = 0.024**), i.e. ~−5.6
t ha⁻¹ yr⁻¹ over the 21 years. Per pixel, **37.1 % of the basin shows a
significant decreasing trend and only 0.1 % a significant increasing trend**
(p < 0.05; the remainder no significant trend), so wherever a monotonic signal
exists it is overwhelmingly downward.

> **Two-date caveat (methodological result).** The raw endpoint comparison is
> *misleading*: 2005 was a dry, low-erosivity year (mean *A* = 8.2) and 2025 a
> wet one (mean *A* = 11.8), so a naïve 2005→2025 difference suggests erosion
> *rose* (+3.6 t ha⁻¹ yr⁻¹) — the opposite of the significant multi-year trend.
> This demonstrates why a two-epoch design is unreliable in a climate-noisy basin
> and motivates the full-trajectory approach.

*(Full annual table: `outputs/tables/annual_soil_loss.csv`; trajectory figure:
`outputs/figures/annual_soil_loss_trajectory.png`.)*

### 3.2 Factor trajectories (basin means)

| Factor | 2005 | 2025 | 21-yr mean | Behaviour |
|---|---|---|---|---|
| R (MJ mm ha⁻¹ h⁻¹ yr⁻¹) | 74.9 | 121.3 | 114.6 | highly variable (CV 27 %); drives *A* (r = 0.94) |
| K (t ha h ha⁻¹ MJ⁻¹ mm⁻¹) | 0.031 | 0.031 | 0.031 | time-invariant |
| LS (–) | 7.18 | 7.18 | 7.18 | time-invariant |
| C (–) | 0.621 | 0.530 | 0.528 | lower after 2005 (vegetation greening) |
| P (–) | 0.898 | 0.917 | ~0.91 | ~stable |

Rainfall erosivity is the pacemaker of inter-annual erosion. Vegetation cover
improved relative to the 2005 baseline (C fell from 0.62 to ~0.53 and stayed
there), which is the persistent land-cover signal underlying the downward trend
(§3.4). The support factor is effectively constant.

### 3.3 Land cover, 2005 → 2025 (basin area %)

| Class | 2005 | 2025 |
|---|---|---|
| Forest | 2.0 | 2.6 |
| Shrubland/rangeland | 81.4 | 70.4 |
| Cropland | 12.1 | 9.8 |
| Bare / rock | 3.2 | 8.8 |
| Water | 0.1 | ~0 |
| Built-up | 1.3 | 8.5 |

The basin is dominated by shrubland/rangeland. Over the period, shrubland
contracted (~81→70 %) while **bare/rock expanded (3.2→8.8 %)** and cropland
declined (12.1→9.8 %) — a localised land-degradation signal. *(The large
built-up increase is likely inflated by bare/built spectral confusion in the OLI
era and should be treated cautiously or merged with bare/rock; see caveats.)*

### 3.4 Attribution — chained annual LMDI (2005→2025)

Summed over all 20 annual steps, the exact decomposition of the net change
(cumulative, `outputs/tables/chained_lmdi.csv`):

| Term | Cumulative contribution (t ha⁻¹ yr⁻¹) |
|---|---|
| Climate (ΣΔA_R) | **+6.77** |
| Cover (ΣΔA_C) | **−3.52** |
| Practice (ΣΔA_P) | +0.34 |
| **Net ΔA** | **+3.59** |
| Residual | ~5×10⁻⁹ (exact) |

The two drivers pull in opposite directions: **rainfall erosivity contributes
positively** (the 2025 endpoint was wet), while **land cover contributes
persistently negatively (−3.5)** through vegetation greening — the mechanism
behind the significant *downward* trend once climate noise is removed. Because
the endpoints bracket a dry and a wet year, the *net* is positive even though the
underlying trend is negative; the year-by-year contributions (not just the sum)
tell the fuller story and are plotted in `timeseries_attribution.png`.

### 3.5 Whole-period endpoint decomposition (secondary, endpoint-sensitive)

For completeness, the single-step 2005↔2025 decomposition gives ΔA = **+3.59**
= climate **+5.19** + land-cover **−1.59**, and the per-pixel dominant-driver map
is **80.7 % climate-intensifying** — a direct consequence of the wet 2025 vs dry
2005 endpoints. We report this only to contrast it with the trend analysis
(§3.1): it illustrates the endpoint sensitivity that the time-series design
overcomes, and should **not** be read as evidence that erosion is genuinely
intensifying.

---

## Key figures to produce (for the results section)

1. Study-area / watershed location map (DEM hillshade + outlet).
2. **Annual soil-loss trajectory** (basin-mean *A* with 3-yr moving average) — the
   headline figure (`annual_soil_loss_trajectory.png`).
3. **Per-pixel trend map** — Theil–Sen slope + Mann–Kendall significance
   (`trend_sen_slope.tif`, `trend_class.tif`).
4. **Cumulative chained-LMDI** driver trajectory (`timeseries_attribution.png`).
5. Endpoint soil-loss maps A₂₀₀₅, A₂₀₂₅ + change map.
6. Land-cover maps 2005 / 2025 (+ optional animated/faceted annual series).
7. Factor maps (R, K, LS, C, P) for representative years.

## Open items / caveats to disclose

- **Endpoint sensitivity:** the 2005 and 2025 endpoints are a dry and a wet year;
  headline findings use the multi-year trend, not the endpoint difference.
- LULC accuracy is vs MODIS seed labels, not independent ground truth
  (per-year OA ≈ 0.78–0.84, κ ≈ 0.73–0.81).
- **Built-up class likely over-classified** in the OLI era (bare/built spectral
  confusion, 1.3→8.5 %); consider merging bare+built or manual correction.
- 2012 is a Landsat gap: NDVI interpolated (2011/2013), land cover held from 2011.
- P land-use × slope table assumes contour/terrace practice on gentle cropland;
  test sensitivity to these values.
- Water class under-detected (reservoir); negligible for erosion.
- LS shows extreme values in concentrated-flow cells (max *A* thousands
  t ha⁻¹ yr⁻¹ in a few drainage pixels); basin means/medians are robust but
  consider capping LS for map display.
- Watershed area 4,777 km² vs ~5,400 km² in some literature (different outlet).
