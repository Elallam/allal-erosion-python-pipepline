/**
 * article1_lulc_classification.js — supervised LULC for the P/C factors.
 *
 * Random-Forest land-cover classification of the Allal El Fassi watershed for
 * both epochs (2005 Landsat-5 TM, 2024 Landsat-8/9 OLI), with cloud masking,
 * harmonised surface-reflectance composites, a 70/30 accuracy assessment, and
 * GeoTIFF export. Outputs go to Drive folder `allal_erosion_raw` as
 * `lulc_2005`, `lulc_2024` — download them into `data/raw/lulc/`.
 *
 * TRAINING IS AUTOMATIC — no drawing, no assets. Training points are seeded per
 * epoch from MODIS MCD12Q1 (IGBP, 500 m) remapped to our 6 classes, then a
 * FIXED, bounded number of points per class is drawn (stratifiedSample). The RF
 * then classifies the 30 m Landsat stack. Using one label source + one remap for
 * BOTH epochs keeps the 2005->2024 change comparable. A bounded sample also
 * avoids the "Computed value is too large" error you get when sampleRegions
 * grabs every pixel inside hand-drawn polygons.
 *
 * Keep AOI / epochs / export folder in sync with download_inputs.js and
 * config/config.yaml. The class CODES below must match `P_LOOKUP` in
 * notebooks/02_factors.ipynb.
 */

// ===========================================================================
// 0 · Settings  (mirror download_inputs.js / config.yaml)
// ===========================================================================
var aoi = ee.Geometry.Rectangle([-5.55, 32.90, -4.10, 34.10]);   // = config.yaml aoi.bbox; fully encloses the 4,777 km² watershed (nb 01 clips to boundary)
var EPOCHS = [2005, 2024];
var EXPORT_FOLDER = 'allal_erosion_raw';
var CLASS_PROPERTY = 'class';
var N_TREES = 150;
var TRAIN_FRACTION = 0.7;          // 70/30 train/validation split
var POINTS_PER_CLASS = 400;        // bounded seed points per class (keeps RF small)

// Class scheme — edit to your legend. Codes feed P_LOOKUP in nb 02.
var CLASSES = [
  {code: 1, name: 'Forest',          color: '1a9641'},
  {code: 2, name: 'Shrub/Rangeland', color: 'a6d96a'},
  {code: 3, name: 'Cropland',        color: 'ffffbf'},
  {code: 4, name: 'Bare/Rock',       color: 'd7191c'},
  {code: 5, name: 'Water',           color: '2c7fb8'},
  {code: 6, name: 'Built-up',        color: '7a0177'}
];
var PALETTE = CLASSES.map(function (c) { return c.color; });
var CODES = CLASSES.map(function (c) { return c.code; });

Map.centerObject(aoi, 9);

// ===========================================================================
// 1 · Cloud-masked, harmonised annual composite
// ===========================================================================
function maskL2(img) {
  // QA_PIXEL bits: 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow (C2 L2, all sensors)
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 1).eq(0)
    .and(qa.bitwiseAnd(1 << 2).eq(0))
    .and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  return img.updateMask(clear);
}

// rename each sensor's SR bands to common names, then scale to reflectance
function harmonise(img, sensor) {
  var map = (sensor === 'TM')
    ? {SR_B1: 'blue', SR_B2: 'green', SR_B3: 'red',
       SR_B4: 'nir',  SR_B5: 'swir1', SR_B7: 'swir2'}
    : {SR_B2: 'blue', SR_B3: 'green', SR_B4: 'red',
       SR_B5: 'nir',  SR_B6: 'swir1', SR_B7: 'swir2'};
  var from = Object.keys(map), to = from.map(function (k) { return map[k]; });
  var sr = img.select(from, to).multiply(0.0000275).add(-0.2);
  return sr.copyProperties(img, ['system:time_start']);
}

// stable terrain predictors (improve separability of forest/bare on slopes)
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().rename('elevation');
var slope = ee.Terrain.slope(dem).rename('slope');

var PREDICTORS = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2',
                  'ndvi', 'ndwi', 'elevation', 'slope'];

function composite(year) {
  var start = year + '-01-01', end = year + '-12-31';
  var col, sensor;
  if (year <= 2011) {
    col = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2'); sensor = 'TM';
  } else {
    col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
            .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')); sensor = 'OLI';
  }
  var sr = col.filterDate(start, end).filterBounds(aoi)
              .map(maskL2)
              .map(function (img) { return harmonise(img, sensor); })
              .median();
  var ndvi = sr.normalizedDifference(['nir', 'red']).rename('ndvi');
  var ndwi = sr.normalizedDifference(['green', 'nir']).rename('ndwi');
  return sr.addBands([ndvi, ndwi, dem, slope]).select(PREDICTORS).clip(aoi);
}

// ===========================================================================
// 2 · Automatic labels from MODIS MCD12Q1 (IGBP) remapped to our 6 classes
// ===========================================================================
// MODIS runs 2001–2023; for years beyond that we use the latest available map
// (2024 -> 2023) just to SEED training points. The classified output is still
// the real 30 m Landsat composite for that epoch.
var IGBP_FROM = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
//               forests(1-5)->1  shrub/savanna/grass/wetland(6-11)->2
//               crop(12)->3 urban(13)->6 cropmosaic(14)->3 snow(15)->4
//               barren(16)->4 water(17)->5
var IGBP_TO   = [1, 1, 1, 1, 1, 2, 2, 2, 2,  2,  2,  3,  6,  3,  4,  4,  5];

function labelImage(year) {
  var ly = Math.min(year, 2023);              // MODIS availability cap
  var lc = ee.ImageCollection('MODIS/061/MCD12Q1')
             .filterDate(ly + '-01-01', ly + '-12-31')
             .first().select('LC_Type1');
  return lc.remap(IGBP_FROM, IGBP_TO).rename(CLASS_PROPERTY).clip(aoi);
}

// ===========================================================================
// 3 · Train RF, assess 70/30 accuracy, classify, export — per epoch
// ===========================================================================
function runEpoch(year) {
  var img = composite(year);
  Map.addLayer(img, {bands: ['red', 'green', 'blue'], min: 0, max: 0.3},
               'composite ' + year, false);

  var labels = labelImage(year);
  Map.addLayer(labels, {min: 1, max: CODES.length, palette: PALETTE},
               'MODIS labels ' + year, false);

  // draw a FIXED number of points per class from the label image, sampling the
  // Landsat predictor stack there. Bounded -> no "Computed value is too large".
  var samples = img.addBands(labels).stratifiedSample({
    numPoints: POINTS_PER_CLASS,
    classBand: CLASS_PROPERTY,
    region: aoi,
    scale: 30,
    seed: 42,
    geometries: false,
    tileScale: 8
  }).randomColumn('rnd', 42);

  var train = samples.filter(ee.Filter.lt('rnd', TRAIN_FRACTION));
  var valid = samples.filter(ee.Filter.gte('rnd', TRAIN_FRACTION));

  var classifier = ee.Classifier.smileRandomForest(N_TREES).train({
    features: train, classProperty: CLASS_PROPERTY, inputProperties: PREDICTORS
  });

  // accuracy on the held-out 30% (this is accuracy vs the MODIS seed labels)
  var cm = valid.classify(classifier).errorMatrix(CLASS_PROPERTY, 'classification');
  print(year + ' confusion matrix', cm);
  print(year + ' overall accuracy', cm.accuracy());
  print(year + ' kappa', cm.kappa());
  print(year + ' n train / valid', train.size(), valid.size());

  var lulc = img.classify(classifier).rename('lulc').toByte().clip(aoi);
  Map.addLayer(lulc, {min: 1, max: CODES.length, palette: PALETTE}, 'LULC ' + year);

  Export.image.toDrive({
    image: lulc, description: 'lulc_' + year, folder: EXPORT_FOLDER,
    fileNamePrefix: 'lulc_' + year, region: aoi, scale: 30,
    crs: 'EPSG:4326', maxPixels: 1e13
  });
}

EPOCHS.forEach(runEpoch);
print('Run -> check accuracy/kappa in Console -> open Tasks tab -> Run both exports.');
