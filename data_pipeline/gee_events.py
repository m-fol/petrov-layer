"""Event-level Earth Engine export: was the sky clear, and did radar show a change, at each event / placebo point?

    python data_pipeline/gee_events.py --project YOUR_PROJECT --points data/events/event_points.csv \
        --drive-folder petrov_layer_events --limit 300        # small test first
    python data_pipeline/gee_events.py --project YOUR_PROJECT --points data/events/event_points.csv \
        --drive-folder petrov_layer_events                    # then everything

Per point (UCDP event or placebo date, see scripts/build_event_points.py) it records:
  modis_terra_clear / modis_aqua_clear : 1 if the MODIS daily cloud state (state_1km bits 0-1 == 0) was clear on the date,
                                         0 if not, empty if no MODIS observation. Same proxy as the observability audit.
  s1_days_first                         : days from the date to the first Sentinel-1 IW VV+VH acquisition within 7 days (99 = none)
  s1_dvv_1km, s1_dvh_1km                : mean backscatter change (post minus pre, dB) within 1 km
  s1_dvv_cell, s1_dvh_cell              : the same within 2.5 km (about the 0.05-degree alert cell)
Post = first 7 days from the date, pre = the 30 days before. The definitions match gee_features.py (alerts).
"""
import argparse

import pandas as pd

import ee

S1_PRE, S1_POST = 30, 7


def padded(col, names):
    """Merge a fully masked dummy image so that mean() of an empty collection still has the bands."""
    dummy = ee.Image.constant([0.0] * len(names)).toFloat().rename(names).updateMask(ee.Image.constant(0))
    return col.map(lambda i: ee.Image(i).toFloat()).merge(ee.ImageCollection([dummy]))


def mean_in(img, g, scale):
    return img.reduceRegion(ee.Reducer.mean(), g, scale, maxPixels=1e9, bestEffort=True, tileScale=4)


def modis_clear(coll_id, d, pt):
    blank = ee.Image.constant(0).toInt32().rename("state_1km").updateMask(ee.Image.constant(0))
    col = (ee.ImageCollection(coll_id).filterDate(d, d.advance(1, "day")).select("state_1km")
           .map(lambda i: ee.Image(i).toInt32()))
    img = col.merge(ee.ImageCollection([blank])).mosaic()
    clear = img.bitwiseAnd(3).eq(0).updateMask(img.mask())
    return clear.reduceRegion(ee.Reducer.first(), pt, 1000).get("state_1km")


def point_features(f):
    pt = f.geometry()
    g1, gc = pt.buffer(1000), pt.buffer(2500)
    d = ee.Date(f.get("date"))
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(gc)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(["VV", "VH"]))
    post = s1.filterDate(d, d.advance(S1_POST, "day")).sort("system:time_start")
    pre = s1.filterDate(d.advance(-S1_PRE, "day"), d)
    diff = padded(post, ["VV", "VH"]).mean().subtract(padded(pre, ["VV", "VH"]).mean())
    d1, dc = mean_in(diff, g1, 20), mean_in(diff, gc, 20)
    days = ee.Algorithms.If(post.size().gt(0), ee.Date(post.first().get("system:time_start")).difference(d, "day"), 99)
    return ee.Feature(None, {
        "point_id": f.get("point_id"),
        "modis_terra_clear": modis_clear("MODIS/061/MOD09GA", d, pt),
        "modis_aqua_clear": modis_clear("MODIS/061/MYD09GA", d, pt),
        "s1_days_first": days,
        "s1_dvv_1km": d1.get("VV"), "s1_dvh_1km": d1.get("VH"),
        "s1_dvv_cell": dc.get("VV"), "s1_dvh_cell": dc.get("VH"),
    })


ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--points", default="data/events/event_points.csv")
ap.add_argument("--chunk", type=int, default=1500)
ap.add_argument("--limit", type=int, default=None, help="export a random sample of this many points (test run)")
ap.add_argument("--drive-folder", default="petrov_layer_events")
ap.add_argument("--prefix", default="petrov_events")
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
