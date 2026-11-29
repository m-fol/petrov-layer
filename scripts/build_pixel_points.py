"""Stage 2, step 1 (local): position of each alert's fire, for the pixel-level land-cover export. See PREREGISTRATION_detector_round2.md.

    python scripts/build_pixel_points.py

For every alert of the five data sets, the mean position of the VIIRS detections inside its cell on the alert day (cell centre if none matches).
Writes data/plus3_points/all.csv with columns key (dataset:alert_id), dataset, alert_id, plon, plat.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL = 0.05
SETS = {  # name: (alerts, firms folders, origin lon0,lat0)
    "main": ("data/real_alerts_shape.csv", ["data/firms"], (35.00003, 47.5)),
    "forward": ("data/forward/real_alerts.csv", ["data/firms_forward"], (35.00003, 47.5)),
    "south": ("data/zap/real_alerts.csv", ["data/zap/firms"], (32.00004, 45.80089)),
    "luhansk": ("data/luhansk/real_alerts.csv", ["data/luhansk/firms"], (38.50003, 48.4)),
    "south_fwd": ("data/south_fwd/real_alerts.csv", ["data/south_fwd/firms"], (32.00004, 45.80089)),
}
parts = []
for name, (alerts, folders, (lon0, lat0)) in SETS.items():
    frames = []
    for folder in folders:
        for p in sorted((ROOT / folder).glob("VIIRS*.csv")):
            frames.append(pd.read_csv(p, low_memory=False)[["latitude", "longitude", "acq_date", "acq_time"]])
    det = pd.concat(frames, ignore_index=True).drop_duplicates()
    det["cx"] = np.floor((det["longitude"] - lon0) / CELL).astype(int)
    det["cy"] = np.floor((det["latitude"] - lat0) / CELL).astype(int)
    m = det.groupby(["cx", "cy", "acq_date"]).agg(plon=("longitude", "mean"), plat=("latitude", "mean")).reset_index()
    al = pd.read_csv(ROOT / alerts, usecols=["alert_id", "date", "cx", "cy", "lon", "lat"])
    j = al.merge(m, left_on=["cx", "cy", "date"], right_on=["cx", "cy", "acq_date"], how="left")
    miss = int(j["plon"].isna().sum())
    j["plon"], j["plat"] = j["plon"].fillna(j["lon"]), j["plat"].fillna(j["lat"])
    j["dataset"], j["key"] = name, name + ":" + j["alert_id"].astype(str)
    parts.append(j[["key", "dataset", "alert_id", "plon", "plat"]])
    print(f"{name}: {len(j)} alerts, {miss} without a matching detection (cell centre used)")
out = pd.concat(parts, ignore_index=True)
(ROOT / "data/plus3_points").mkdir(exist_ok=True)
out.to_csv(ROOT / "data/plus3_points/all.csv", index=False)
print(f"{len(out)} points -> data/plus3_points/all.csv")
