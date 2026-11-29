"""Long-window recurrence features (F5), from FIRMS VIIRS detections only. See PREREGISTRATION_detector_round2.md.

    python scripts/build_annual_features.py --alerts data/real_alerts_shape.csv --firms data/firms_2021_main,data/firms --out data/plus2/main.csv

--firms takes one or more comma-separated folders of VIIRS*.csv files; together they must cover the 365 days before the first alert.
Per alert, within 1 km of the cell centre over the 365 days before the alert day (alert day excluded):
  rec365_days    distinct days with a detection         rec365_n       number of detections
  rec365_months  distinct calendar months with a detection   rec365_night  night share of those detections
  rec_ly_n       detections in the 31-day window centred one year earlier      rec_ly_any   its indicator
and within 5 km: rec365_days_5km   distinct days with a detection.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--alerts", required=True)
ap.add_argument("--firms", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

frames = []
for folder in a.firms.split(","):
    for p in sorted(Path(folder).glob("VIIRS*.csv")):
        d = pd.read_csv(p, low_memory=False)
        frames.append(d[["latitude", "longitude", "acq_date", "acq_time", "daynight"]])
det = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"])
det["day"] = pd.to_datetime(det["acq_date"])
lat_ref = det["latitude"].mean()
kx, ky = 111.32 * np.cos(np.radians(lat_ref)), 110.57
x, y = det["longitude"].to_numpy() * kx, det["latitude"].to_numpy() * ky
dnum = (det["day"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
month = det["day"].dt.month.to_numpy()
night = (det["daynight"].astype(str).str.upper() == "N").to_numpy().astype(float)
tree = cKDTree(np.c_[x, y])
print(f"{len(det)} VIIRS detections, {det.day.min().date()} .. {det.day.max().date()}")

al = pd.read_csv(a.alerts, usecols=["alert_id", "date", "lon", "lat"])
al["day"] = pd.to_datetime(al["date"])
ax_, ay_ = al["lon"].to_numpy() * kx, al["lat"].to_numpy() * ky
adn = (al["day"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
first = det["day"].min()
trunc = int((al["day"] - pd.Timedelta(days=365) < first).sum())
print(f"alerts whose 365-day window starts before the first detection date ({first.date()}): {trunc}")

rows = []
for i in range(len(al)):
    idx = np.asarray(tree.query_ball_point([ax_[i], ay_[i]], 5.0), dtype=int)
    row = {"alert_id": al["alert_id"].iat[i]}
    if len(idx):
        off = adn[i] - dnum[idx]
        d = np.hypot(x[idx] - ax_[i], y[idx] - ay_[i])
        prev = (off >= 1) & (off <= 365)
        near = prev & (d <= 1.0)
        row["rec365_days_5km"] = float(len(np.unique(dnum[idx][prev])))
        row["rec365_days"] = float(len(np.unique(dnum[idx][near])))
        row["rec365_n"] = float(near.sum())
        row["rec365_months"] = float(len(np.unique(month[idx][near])))
        row["rec365_night"] = float(night[idx][near].mean()) if near.any() else 0.0
        ly = (d <= 1.0) & (off >= 365 - 15) & (off <= 365 + 15)
        row["rec_ly_n"] = float(ly.sum())
        row["rec_ly_any"] = float(ly.any())
    else:
        row.update(rec365_days_5km=0.0, rec365_days=0.0, rec365_n=0.0, rec365_months=0.0, rec365_night=0.0, rec_ly_n=0.0, rec_ly_any=0.0)
    rows.append(row)
out = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
print(f"{len(out)} alerts -> {a.out}")
print(out.drop(columns="alert_id").describe().loc[["mean", "50%", "max"]].round(2).to_string())
