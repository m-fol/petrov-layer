"""Step 3 - compute optical / radar / atmospheric / weather / land-cover features in Google Earth Engine.

Two export jobs, both written to your Google Drive as CSV:

  (a) per-alert features for every row of data/candidates.csv
        python data_pipeline/gee_features.py alerts --project YOUR_GEE_PROJECT \
            --candidates data/candidates.csv --chunk 1500

  (b) the cell x month observability table for the audit
        python data_pipeline/gee_features.py observability --project YOUR_GEE_PROJECT \
            --candidates data/candidates.csv --start 2022-03-01 --end 2024-02-29

Then download the CSVs from Drive folder `petrov_layer` into data/gee/ and run
assemble.py. Watch progress at https://code.earthengine.google.com/tasks .

Setup (once):  pip install earthengine-api  &&  earthengine authenticate
You need a Google Cloud project registered for Earth Engine (noncommercial
research use is free): https://code.earthengine.google.com/register

Every window and threshold below is a methodological choice: write it in the
paper's data section and keep it fixed across experiments.
"""
import argparse

import pandas as pd

import ee

S2_CLEAR = 0.60          # Cloud Score+ cs_cdf threshold for a clear pixel
PRE_S2, POST_S2 = 40, 12  # days before / after the alert for optical composites
PRE_S1, POST_S1 = 30, 7
CO_BASE = (60, 14)        # baseline window for the CO anomaly: d-60 .. d-14
DRIVE_FOLDER = "petrov_layer"


def cell_geom(lon, lat, size):
    h = size / 2
    return ee.Geometry.Rectangle([lon - h, lat - h, lon + h, lat + h])


def mean_in(img, g, scale):
    return img.reduceRegion(ee.Reducer.mean(), g, scale, maxPixels=1e9, bestEffort=True, tileScale=4)


def padded(col, names):
    """Merge a fully masked all-zero image carrying `names` into `col`, so median()/mean()/stdDev of an
    EMPTY collection still returns an image with those bands (all masked) instead of a bandless one,
    which would make Image.subtract fail. Real pixels are unaffected because the dummy is masked."""
    dummy = (ee.Image.constant([0.0] * len(names)).toFloat().rename(names)
             .updateMask(ee.Image.constant(0)))
    # cast real images too: some bands carry a value range (e.g. Float<-1,1>) that clashes with the dummy
    return col.map(lambda i: ee.Image(i).toFloat()).merge(ee.ImageCollection([dummy]))


def alert_features(f):
    g = f.geometry()
    d = ee.Date(f.get("date"))
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(g)
          .linkCollection(csp, ["cs_cdf"]))

    def idx(img):
        clear = img.select("cs_cdf").gte(S2_CLEAR)
        nbr = img.normalizedDifference(["B8", "B12"]).rename("nbr")
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
        return nbr.addBands(ndvi).updateMask(clear).copyProperties(img, ["system:time_start"])

    pre = padded(s2.filterDate(d.advance(-PRE_S2, "day"), d).map(idx), ["nbr", "ndvi"]).median()
    post_col = s2.filterDate(d, d.advance(POST_S2, "day"))
    post = padded(post_col.map(idx), ["nbr", "ndvi"]).median()
    diff = mean_in(pre.subtract(post), g, 20)

    def clear_frac(img):
        c = mean_in(img.select("cs_cdf").gte(S2_CLEAR), g, 60).get("cs_cdf")
        return img.set("clear", ee.Algorithms.If(c, c, 0))

    scored = post_col.map(clear_frac).sort("clear", False)
    has_s2 = scored.size().gt(0)
    best = ee.Image(scored.first())
    s2_clear = ee.Algorithms.If(has_s2, best.get("clear"), 0)
    s2_days = ee.Algorithms.If(has_s2, ee.Date(best.get("system:time_start")).difference(d, "day"), 99)

    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(g)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(["VV", "VH"]))
    s1_post = s1.filterDate(d, d.advance(POST_S1, "day")).sort("system:time_start")
    s1_post_m = padded(s1_post, ["VV", "VH"]).mean()
    s1_pre_m = padded(s1.filterDate(d.advance(-PRE_S1, "day"), d), ["VV", "VH"]).mean()
    s1_diff = mean_in(s1_post_m.subtract(s1_pre_m), g, 20)
    s1_days = ee.Algorithms.If(s1_post.size().gt(0),
                               ee.Date(s1_post.first().get("system:time_start")).difference(d, "day"), 99)

    co = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CO").select("CO_column_number_density").filterBounds(g)
    base = co.filterDate(d.advance(-CO_BASE[0], "day"), d.advance(-CO_BASE[1], "day"))
    cn = ["CO_column_number_density"]
    base_p = padded(base, cn)
    co_anom = padded(co.filterDate(d, d.advance(1, "day")), cn).mean().subtract(base_p.mean()).divide(
        base_p.reduce(ee.Reducer.stdDev()).max(1e-6))
    co_v = mean_in(co_anom.rename("co"), g, 1113.2).get("co")

    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    e_day = era.filterDate(d, d.advance(1, "day")).first().select(
        ["temperature_2m_max", "dewpoint_temperature_2m", "u_component_of_wind_10m_max",
         "v_component_of_wind_10m_max", "volumetric_soil_water_layer_1"])
    precip = era.filterDate(d.advance(-7, "day"), d).select("total_precipitation_sum").sum().rename("precip7")
    e = mean_in(e_day.addBands(precip), g.centroid().buffer(5000), 11132)

    wc = ee.Image(ee.ImageCollection("ESA/WorldCover/v200").first()).select("Map")
    lc = mean_in(wc.eq(40).rename("crop").addBands(wc.eq(10).rename("forest"))
                 .addBands(wc.eq(50).rename("built")), g, 100)

    return ee.Feature(None, {
        "alert_id": f.get("alert_id"),
        "s2_dnbr": diff.get("nbr"), "s2_dndvi": diff.get("ndvi"),
        "s2_cloud_frac": ee.Number(1).subtract(s2_clear), "s2_days_since_clear": s2_days,
        "s1_dvv": s1_diff.get("VV"), "s1_dvh": s1_diff.get("VH"), "s1_days_since_obs": s1_days,
        "s5p_co_anom": co_v,
        "t2m_max_k": e.get("temperature_2m_max"), "td2m_k": e.get("dewpoint_temperature_2m"),
        "u10_max": e.get("u_component_of_wind_10m_max"), "v10_max": e.get("v_component_of_wind_10m_max"),
        "soil_moisture": e.get("volumetric_soil_water_layer_1"), "precip_7d_m": e.get("precip7"),
        "cropland_frac": lc.get("crop"), "forest_frac": lc.get("forest"), "built_frac": lc.get("built"),
    })


def export_alerts(a):
    cand = pd.read_csv(a.candidates)
    size = float(cand["cell_size_deg"].iloc[0]) if "cell_size_deg" in cand else 0.05
    for k, i in enumerate(range(0, len(cand), a.chunk)):
        part = cand.iloc[i:i + a.chunk]
        fc = ee.FeatureCollection([
            ee.Feature(cell_geom(r.lon, r.lat, size), {"alert_id": r.alert_id, "date": r.date})
            for r in part.itertuples()])
        task = ee.batch.Export.table.toDrive(
            collection=fc.map(alert_features), description=f"petrov_alerts_{k:03d}",
            folder=DRIVE_FOLDER, fileFormat="CSV")
        task.start()
        print(f"started petrov_alerts_{k:03d} ({len(part)} alerts)")


def s5p_valid_days(d0, n_days):
    """Number of distinct UTC days with a valid CO retrieval, per pixel.

    The GEE Sentinel-5P L3 collection stores one image per ORBIT, so a plain
    .count() over a month counts orbits (several per day at high latitude) and
    overstates how often the atmosphere was observed. We mosaic each day first.
    The fully-masked blank image keeps the band present on days with no data.
    UNTESTED against a live Earth Engine session: run one month first.
    """
    co = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CO").select("CO_column_number_density")
    blank = ee.ImageCollection([ee.Image.constant(0).rename("CO_column_number_density")
                                .updateMask(ee.Image.constant(0))])

    def one_day(i):
        a0 = d0.advance(ee.Number(i), "day")
        day = co.filterDate(a0, a0.advance(1, "day")).merge(blank).mosaic()
        return day.mask().rename("valid")

    return ee.ImageCollection(ee.List.sequence(0, n_days - 1).map(one_day)).sum()


def export_observability(a):
    cand = pd.read_csv(a.candidates)
    size = float(cand["cell_size_deg"].iloc[0]) if "cell_size_deg" in cand else 0.05
    cells = cand.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]]
    fc = ee.FeatureCollection([ee.Feature(cell_geom(r.lon, r.lat, size), {"cell_id": int(r.cell_id),
                                                                         "lon": r.lon, "lat": r.lat})
                               for r in cells.itertuples()])
    region = fc.geometry().bounds()
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    for mo in pd.period_range(a.start, a.end, freq="M"):
        d0 = ee.Date(mo.start_time.strftime("%Y-%m-%d"))
        d1 = d0.advance(1, "month")
        s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(d0, d1)
              .linkCollection(csp, ["cs_cdf"]))
        # NOTE: overlapping S2 tiles/orbits can count one day twice; both counts are
        # affected equally, so the clear *fraction* used by the audit is robust to it.
        s2_acq = s2.select("cs_cdf").count().rename("s2_acquisitions")
        s2_clear = s2.map(lambda i: i.select("cs_cdf").gte(S2_CLEAR).unmask(0)).sum().rename("s2_clear_obs")
        s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region).filterDate(d0, d1)
              .filter(ee.Filter.eq("instrumentMode", "IW")).select("VV").count().rename("s1_obs"))
        # thermal observability proxy: MODIS daily cloud state (bits 0-1 == 0 -> clear)
        mod = (ee.ImageCollection("MODIS/061/MOD09GA").filterDate(d0, d1).select("state_1km")
               .map(lambda i: i.bitwiseAnd(3).eq(0)).sum().rename("viirs_clear_nights"))
        s5 = s5p_valid_days(d0, mo.days_in_month).rename("s5p_valid_days")
        stack = s2_acq.addBands(s2_clear).addBands(s1).addBands(mod).addBands(s5)
        red = stack.reduceRegions(fc, ee.Reducer.mean(), 200, tileScale=4).map(
            lambda f: f.set({"month": mo.strftime("%Y-%m"), "days": mo.days_in_month}))
        task = ee.batch.Export.table.toDrive(collection=red, description=f"petrov_obs_{mo.strftime('%Y_%m')}",
                                             folder=DRIVE_FOLDER, fileFormat="CSV",
                                             selectors=["cell_id", "lon", "lat", "month", "days",
                                                        "s2_acquisitions", "s2_clear_obs", "s1_obs",
                                                        "viirs_clear_nights", "s5p_valid_days"])
        task.start()
        print(f"started petrov_obs_{mo}")


ap = argparse.ArgumentParser()
ap.add_argument("job", choices=["alerts", "observability"])
ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
ap.add_argument("--candidates", default="data/candidates.csv")
ap.add_argument("--chunk", type=int, default=1500)
ap.add_argument("--start", default="2022-03-01")
ap.add_argument("--end", default="2024-02-29")
ap.add_argument("--drive-folder", default=DRIVE_FOLDER,
                help="Google Drive folder for the CSVs; use a different one per study region so file names do not clash")
args = ap.parse_args()
DRIVE_FOLDER = args.drive_folder
ee.Initialize(project=args.project)
(export_alerts if args.job == "alerts" else export_observability)(args)
