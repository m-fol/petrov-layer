"""Extra sensor/shape features for the detector test, computed from FIRMS VIIRS detections only. See PREREGISTRATION_detector_features.md.

    python scripts/build_extra_features.py --alerts data/real_alerts_shape.csv --firms data/firms --origin 35.00003,47.5 --out data/plus/main.csv

Writes one row per alert: alert_id plus
  F1  nbr{5,10,25}_n0, nbr{5,10,25}_frp0, nbr{5,10,25}_p3     detections / summed FRP on the alert day and detections on the previous 3 days within r km of the cell centre
  F2  bt4_mean, bt4_max, bt5_mean, bt45_delta, pix_area         over the VIIRS detections inside the alert's cell on the alert day
  F3  rec30_days, rec30_n, rec30_night                          within 2.5 km over the previous 30 days
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--alerts", required=True)
ap.add_argument("--firms", required=True)
ap.add_argument("--origin", required=True, help="lon0,lat0 of the 0.05-degree grid used to build the alerts")
ap.add_argument("--out", required=True)
a = ap.parse_args()
lon0, lat0 = [float(v) for v in a.origin.split(",")]
CELL = 0.05

frames = []
for p in sorted(Path(a.firms).glob("VIIRS*.csv")):
    d = pd.read_csv(p, low_memory=False)
    d["ti4"] = d["bright_ti4"] if "bright_ti4" in d else d["brightness"]
    d["ti5"] = d["bright_ti5"] if "bright_ti5" in d else d["bright_t31"]
    frames.append(d[["latitude", "longitude", "acq_date", "acq_time", "frp", "daynight", "scan", "track", "ti4", "ti5"]])
det = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"])
det["day"] = pd.to_datetime(det["acq_date"])
lat_ref = det["latitude"].mean()
kx, ky = 111.32 * np.cos(np.radians(lat_ref)), 110.57
det["x"], det["y"] = det["longitude"] * kx, det["latitude"] * ky
det["night"] = (det["daynight"].astype(str).str.upper() == "N").astype(float)
det["cx"] = np.floor((det["longitude"] - lon0) / CELL).astype(int)
det["cy"] = np.floor((det["latitude"] - lat0) / CELL).astype(int)
print(f"{len(det)} VIIRS detections, {det.day.min().date()} .. {det.day.max().date()}")

by_day = {}
for day, g in det.groupby("day"):
    by_day[day] = (cKDTree(g[["x", "y"]].to_numpy()), g["frp"].to_numpy(), g["night"].to_numpy())
cell_day = {k: g for k, g in det.groupby(["cx", "cy", "day"])}

al = pd.read_csv(a.alerts, usecols=["alert_id", "date", "lon", "lat", "cx", "cy"])
al["day"] = pd.to_datetime(al["date"])
al["x"], al["y"] = al["lon"] * kx, al["lat"] * ky
R = [5, 10, 25]
rows = []
one = pd.Timedelta(days=1)
for r_ in al.itertuples(index=False):
    pt = np.array([r_.x, r_.y])
    row = {"alert_id": r_.alert_id}
    t0 = by_day.get(r_.day)
    for rad in R:
        if t0 is None:
            row[f"nbr{rad}_n0"] = row[f"nbr{rad}_frp0"] = 0.0
        else:
            idx = t0[0].query_ball_point(pt, rad)
            row[f"nbr{rad}_n0"] = float(len(idx))
            row[f"nbr{rad}_frp0"] = float(t0[1][idx].sum()) if idx else 0.0
        n3 = 0
        for k in (1, 2, 3):
            t = by_day.get(r_.day - k * one)
            if t is not None:
                n3 += len(t[0].query_ball_point(pt, rad))
        row[f"nbr{rad}_p3"] = float(n3)
    g = cell_day.get((r_.cx, r_.cy, r_.day))
    if g is not None and len(g):
        row["bt4_mean"], row["bt4_max"] = g["ti4"].mean(), g["ti4"].max()
        row["bt5_mean"] = g["ti5"].mean()
        row["bt45_delta"] = (g["ti4"] - g["ti5"]).mean()
        row["pix_area"] = (g["scan"] * g["track"]).mean()
    days, n, night = 0, 0, 0.0
    for k in range(1, 31):
        t = by_day.get(r_.day - k * one)
        if t is None:
            continue
        idx = t[0].query_ball_point(pt, 2.5)
        if idx:
            days += 1
            n += len(idx)
            night += float(t[2][idx].sum())
    row["rec30_days"], row["rec30_n"], row["rec30_night"] = float(days), float(n), (night / n if n else 0.0)
    rows.append(row)
out = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
print(f"{len(out)} alerts -> {a.out}; missing F2 for {int(out.bt4_mean.isna().sum())} alerts")
