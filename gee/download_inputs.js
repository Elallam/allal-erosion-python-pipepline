/**
 * download_inputs.js  —  Allal El Fassi RUSLE inputs from Earth Engine.
 *
 * Paste into the GEE Code Editor (code.earthengine.google.com), set the AOI
 * below, Run, then open the Tasks tab and click Run on each export. GeoTIFFs
 * land in your Google Drive folder `allal_erosion_raw`; download them into:
 *     data/raw/dem/        dem_glo30
 *     data/raw/soilgrids/  soilgrids
 *     data/raw/chirps/     chirps_monthly_2005, chirps_monthly_2024
 *     data/raw/landsat/    ndvi_2005, ndvi_2024
 *
 * LULC for the P factor is NOT here — keep that in your own RF classification
 * script, since no global product covers 2005.
 *
 * Keep these in sync with config/config.yaml (epochs, aoi.bbox, r_climatology).
 */

// ---------------------------------------------------------------------------
// AOI  — replace the rectangle with your watershed asset if you have one:
//   var aoi = ee.FeatureCollection('users/you/allal_boundary').geometry();
// Rough bbox for the upper Sebou above the Allal El Fassi dam [W,S,E,N]:
// ---------------------------------------------------------------------------
var aoi = ee.Geometry.Rectangle([-5.20, 33.20, -4.20, 34.05]);
Map.centerObject(aoi, 10);
Map.addLayer(aoi, {color: 'red'}, 'AOI', false);

var EPOCHS = {t0: 2005, t1: 2024};
var R_WINDOW = {t0: [2001, 2010], t1: [2015, 2024]};   // CHIRPS climatology years
var EXPORT_FOLDER = 'allal_erosion_raw';

// ---------------------------------------------------------------------------
// DEM  -> LS    (Copernicus GLO-30, time-invariant)
// ---------------------------------------------------------------------------
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM')
            .mosaic().rename('elevation').clip(aoi);

// ---------------------------------------------------------------------------
// SoilGrids -> K   (sand/silt/clay g/kg, soc dg/kg; 0-5 & 5-15 cm means)
// ---------------------------------------------------------------------------
var soilProps = ['sand', 'silt', 'clay', 'soc'];
var soilDepths = ['0-5cm', '5-15cm'];
var soilBands = [];
soilProps.forEach(function (p) {
  var img = ee.Image('projects/soilgrids-isric/' + p + '_mean');
  soilDepths.forEach(function (d) {
    soilBands.push(img.select(p + '_' + d + '_mean').rename(p + '_' + d));
  });
});
var soilgrids = ee.Image.cat(soilBands).clip(aoi);

// ---------------------------------------------------------------------------
// CHIRPS -> R   (12-band mean monthly total, mm, over a climatology window)
// ---------------------------------------------------------------------------
function chirpsMonthly(y0, y1) {
  var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation');
  var years = ee.List.sequence(y0, y1);
  var months = ee.List.sequence(1, 12).map(function (m) {
    m = ee.Number(m);
    var perYear = ee.ImageCollection(years.map(function (y) {
      var start = ee.Date.fromYMD(ee.Number(y), m, 1);
      return chirps.filterDate(start, start.advance(1, 'month')).sum();
    }));
    return perYear.mean().rename(ee.String('m').cat(m.int().format('%02d')));
  });
  return ee.ImageCollection(months).toBands().clip(aoi);
}

// ---------------------------------------------------------------------------
// Landsat NDVI -> C   (annual median, sensor chosen by epoch)
// ---------------------------------------------------------------------------
function maskL2(img) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 3).eq(0).and(qa.bitwiseAnd(1 << 4).eq(0));
  return img.updateMask(clear);
}
function landsatNDVI(year) {
  var col, nir, red;
  if (year <= 2011) {                                  // Landsat 5 TM
    col = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2');
    nir = 'SR_B4'; red = 'SR_B3';
  } else {                                             // Landsat 8 + 9 OLI
    col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
            .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'));
    nir = 'SR_B5'; red = 'SR_B4';
  }
  return col.filterDate(year + '-01-01', year + '-12-31')
            .filterBounds(aoi).map(maskL2)
            .map(function (img) {
              var sr = img.select([nir, red]).multiply(0.0000275).add(-0.2);
              return sr.normalizedDifference([nir, red]).rename('NDVI');
            })
            .median().rename('NDVI').clip(aoi);
}

// ---------------------------------------------------------------------------
// Build + export
// ---------------------------------------------------------------------------
var chirps_t0 = chirpsMonthly(R_WINDOW.t0[0], R_WINDOW.t0[1]);
var chirps_t1 = chirpsMonthly(R_WINDOW.t1[0], R_WINDOW.t1[1]);
var ndvi_t0 = landsatNDVI(EPOCHS.t0);
var ndvi_t1 = landsatNDVI(EPOCHS.t1);

Map.addLayer(dem, {min: 200, max: 2500}, 'DEM', false);
Map.addLayer(ndvi_t1, {min: 0, max: 0.8}, 'NDVI ' + EPOCHS.t1, false);

function toDrive(image, name, scale) {
  Export.image.toDrive({
    image: image, description: name, folder: EXPORT_FOLDER,
    fileNamePrefix: name, region: aoi, scale: scale,
    crs: 'EPSG:4326', maxPixels: 1e13
  });
}

toDrive(dem, 'dem_glo30', 30);
toDrive(soilgrids, 'soilgrids', 250);
toDrive(chirps_t0, 'chirps_monthly_' + EPOCHS.t0, 5566);
toDrive(chirps_t1, 'chirps_monthly_' + EPOCHS.t1, 5566);
toDrive(ndvi_t0, 'ndvi_' + EPOCHS.t0, 30);
toDrive(ndvi_t1, 'ndvi_' + EPOCHS.t1, 30);

print('6 export tasks queued — open the Tasks tab and Run each.');
