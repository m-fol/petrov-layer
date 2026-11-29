"""Front-line distance feature for the forward alerts (side analysis; see PREREGISTRATION_frontline.md). Never reads labels.

    python scripts/build_frontline_feature.py

Downloads the DeepState daily snapshots for the alert dates (2024-07-08 onward) and writes data/frontline/frontline_features.csv
(alert_id, setting, front_dist_km, front_inside, front_date_used).
"""
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from shapely import points
from shapely.geometry import shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "frontline"
DAILY = D / "daily"
DAILY.mkdir(parents=True, exist_ok=True)
URL = "https://raw.githubusercontent.com/cyterat/deepstate-map-data/main/data/deepstatemap_data_%s.geojson"
FIRST = dt.date(2024, 7, 8)
SETTINGS = {"forward": "data/forward/real_alerts.csv", "south_fwd": "data/south_fwd/real_alerts.csv"}

fwd = Transformer.from_crs(4326, "+proj=aeqd +lat_0=49 +lon_0=31 +datum=WGS84 +units=m", always_xy=True)
ses = requests.Session()


def fetch(day):
    p = DAILY / f"{day:%Y%m%d}.geojson"
    if p.exists():
        return day, True
    for k in range(4):
        try:
            r = ses.get(URL % f"{day:%Y%m%d}", timeout=60)
            if r.status_code == 200:
                p.write_bytes(r.content)
                return day, True
            if r.status_code == 404:
                return day, False
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return day, False


alerts = []
for name, path in SETTINGS.items():
    a = pd.read_csv(ROOT / path, usecols=["alert_id", "date", "lon", "lat"])
    a["setting"] = name
    alerts.append(a)
alerts = pd.concat(alerts, ignore_index=True)
alerts["date"] = pd.to_datetime(alerts["date"]).dt.date
alerts = alerts[alerts["date"] >= FIRST].reset_index(drop=True)
days = sorted(set(alerts["date"]))
lo, hi = min(days), max(days)
allday = [lo + dt.timedelta(i) for i in range((hi - lo).days + 1)]
with ThreadPoolExecutor(max_workers=6) as ex:
    have = {d: ok for d, ok in ex.map(fetch, allday)}
avail = sorted(d for d, ok in have.items() if ok)
print("snapshots available", len(avail), "of", len(allday), "days; missing", len(allday) - len(avail))


def used_day(d):
    c = [x for x in avail if x <= d]
    return c[-1] if c else None


alerts["front_date_used"] = alerts["date"].map(used_day)
alerts = alerts[alerts["front_date_used"].notna()].copy()
out = []
for ud, g in alerts.groupby("front_date_used"):
    gj = json.loads((DAILY / f"{ud:%Y%m%d}.geojson").read_text(encoding="utf-8"))
    geom = shape(gj["features"][0]["geometry"]) if gj["type"] == "FeatureCollection" else shape(gj["geometry"])
    g_m = transform(fwd.transform, geom)
    x, y = fwd.transform(g["lon"].to_numpy(), g["lat"].to_numpy())
    pts = points(x, y)
    inside = np.array([g_m.contains(p) for p in pts])
    b = g_m.boundary
    dist = np.array([b.distance(p) for p in pts]) / 1000.0
    out.append(pd.DataFrame({"alert_id": g["alert_id"].to_numpy(), "setting": g["setting"].to_numpy(), "front_dist_km": dist,
                             "front_inside": inside.astype(int), "front_date_used": ud}))
    print(ud, len(g), flush=True)
res = pd.concat(out, ignore_index=True)
res.to_csv(D / "frontline_features.csv", index=False)
print("alerts with feature", len(res), "of", len(alerts), "alerts from 2024-07-08;", res.groupby("setting").size().to_dict())
print(res.front_dist_km.describe().round(1).to_dict(), "inside share", round(res.front_inside.mean(), 3))
