"""Event-level Sentinel-2 export: does the burn index (dNBR) separate UCDP event dates from placebo dates?

    python data_pipeline/gee_events_optical.py --project YOUR_PROJECT --points data/events/event_points.csv \
        --drive-folder petrov_layer_events_optical --limit 300      # small test first
    python data_pipeline/gee_events_optical.py --project YOUR_PROJECT --points data/events/event_points.csv \
        --drive-folder petrov_layer_events_optical                  # then everything

Same points as gee_events.py. Definitions match gee_features.py (alerts): pre = median of the 40 days before the date,
post = median of the 12 days from the date, only pixels with Cloud Score+ cs_cdf >= 0.6, dNBR = pre - post (burn scar: positive).
Per point, within 1 km and 2.5 km: s2_dnbr_*, s2_dndvi_*. The best (clearest) post scene gives s2_clear_1km (clear-pixel
fraction within 1 km) and s2_days_best (days from the date to that scene, 99 if none).
"""
import argparse

import pandas as pd

import ee

S2_CLEAR, PRE_S2, POST_S2 = 0.60, 40, 12


def padded(col, names):
    dummy = ee.Image.constant([0.0] * len(names)).toFloat().rename(names).updateMask(ee.Image.constant(0))
    return col.map(lambda i: ee.Image(i).toFloat()).merge(ee.ImageCollection([dummy]))


def mean_in(img, g, scale):
    return img.reduceRegion(ee.Reducer.mean(), g, scale, maxPixels=1e9, bestEffort=True, tileScale=4)


def point_features(f):
    pt = f.geometry()
    g1, gc = pt.buffer(1000), pt.buffer(2500)
    d = ee.Date(f.get("date"))
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(gc).linkCollection(csp, ["cs_cdf"])

    def idx(img):
        clear = img.select("cs_cdf").gte(S2_CLEAR)
        nbr = img.normalizedDifference(["B8", "B12"]).rename("nbr")
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
        return nbr.addBands(ndvi).updateMask(clear).copyProperties(img, ["system:time_start"])

    pre = padded(s2.filterDate(d.advance(-PRE_S2, "day"), d).map(idx), ["nbr", "ndvi"]).median()
    post_col = s2.filterDate(d, d.advance(POST_S2, "day"))
    post = padded(post_col.map(idx), ["nbr", "ndvi"]).median()
    diff = pre.subtract(post)
    d1, dc = mean_in(diff, g1, 20), mean_in(diff, gc, 20)

    def clear_frac(img):
        c = mean_in(img.select("cs_cdf").gte(S2_CLEAR), g1, 60).get("cs_cdf")
        return img.set("clear", ee.Algorithms.If(c, c, 0))

    scored = post_col.map(clear_frac).sort("clear", False)
    has = scored.size().gt(0)
    best = ee.Image(scored.first())
    return ee.Feature(None, {
        "point_id": f.get("point_id"),
        "s2_dnbr_1km": d1.get("nbr"), "s2_dndvi_1km": d1.get("ndvi"),
        "s2_dnbr_cell": dc.get("nbr"), "s2_dndvi_cell": dc.get("ndvi"),
        "s2_clear_1km": ee.Algorithms.If(has, best.get("clear"), 0),
        "s2_days_best": ee.Algorithms.If(has, ee.Date(best.get("system:time_start")).difference(d, "day"), 99),
    })


ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--points", default="data/events/event_points.csv")
ap.add_argument("--chunk", type=int, default=1000)
ap.add_argument("--limit", type=int, default=None, help="export a random sample of this many points (test run)")
ap.add_argument("--drive-folder", default="petrov_layer_events_optical")
ap.add_argument("--prefix", default="petrov_events_optical")
a = ap.parse_args()
ee.Initialize(project=a.project)
pts = pd.read_csv(a.points)
if a.limit:
    pts = pts.sample(min(a.limit, len(pts)), random_state=0)
    a.prefix += "_test"
for k, i in enumerate(range(0, len(pts), a.chunk)):
    part = pts.iloc[i:i + a.chunk]
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"point_id": r.point_id, "date": r.date})
                               for r in part.itertuples()])
    task = ee.batch.Export.table.toDrive(collection=fc.map(point_features), description=f"{a.prefix}_{k:03d}",
                                         folder=a.drive_folder, fileFormat="CSV")
    task.start()
    print(f"started {a.prefix}_{k:03d} ({len(part)} points)")
