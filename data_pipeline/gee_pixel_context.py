"""Stage 2 (Earth Engine): land-cover context at the position of each fire. See PREREGISTRATION_detector_round2.md.

    python scripts/build_pixel_points.py                      # local, once
    python data_pipeline/gee_pixel_context.py --project YOUR_PROJECT --points data/plus3_points/all.csv --chunk 1500 --drive-folder petrov_pixel

Per point, from ESA WorldCover v200 (10 m): share of built-up, cropland, tree-cover and grass/shrub pixels within 500 m (wc_built_500, wc_crop_500,
wc_tree_500, wc_grass_500) and share of built-up within 2 km and 5 km (wc_built_2km, wc_built_5km). Output CSVs (columns key + the six features) go to the
Drive folder; download them into data/plus3_gee/ and run `python scripts/assemble_pixel_context.py`.
UNTESTED against a live session: run with --limit 50 first.
"""
import argparse

import pandas as pd

import ee

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--points", default="data/plus3_points/all.csv")
ap.add_argument("--chunk", type=int, default=1500)
ap.add_argument("--drive-folder", default="petrov_pixel")
ap.add_argument("--limit", type=int, default=None, help="export only the first N points (test run)")
a = ap.parse_args()
ee.Initialize(project=a.project)

wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
BUILT, CROP, TREE = wc.eq(50), wc.eq(40), wc.eq(10)
GRASS = wc.eq(30).Or(wc.eq(20))
STACK = ee.Image.cat([BUILT, CROP, TREE, GRASS]).rename(["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500"]).toFloat()


def feats(f):
    g = f.geometry()
    m500 = STACK.reduceRegion(ee.Reducer.mean(), g.buffer(500), 10, maxPixels=1e9, bestEffort=True)
    m2 = BUILT.rename("wc_built_2km").toFloat().reduceRegion(ee.Reducer.mean(), g.buffer(2000), 30, maxPixels=1e9, bestEffort=True)
    m5 = BUILT.rename("wc_built_5km").toFloat().reduceRegion(ee.Reducer.mean(), g.buffer(5000), 60, maxPixels=1e9, bestEffort=True)
    return f.set(m500).set(m2).set(m5)


pts = pd.read_csv(a.points)
if a.limit:
    pts = pts.iloc[:a.limit]
for k, i in enumerate(range(0, len(pts), a.chunk)):
    part = pts.iloc[i:i + a.chunk]
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.plon, r.plat]), {"key": r.key}) for r in part.itertuples()])
    task = ee.batch.Export.table.toDrive(collection=fc.map(feats), description=f"petrov_pixel_{k:03d}", folder=a.drive_folder, fileFormat="CSV",
                                         selectors=["key", "wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"])
    task.start()
    print(f"started petrov_pixel_{k:03d} ({len(part)} points)")
