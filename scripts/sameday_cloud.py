"""Same-day VIIRS detection excess by MODIS sky state (Results, "Cloud or absence of fire").

    python scripts/sameday_cloud.py

Needs runs/events_gee/points_analysed.csv (scripts/analyse_events_gee.py) and the FIRMS files in data/firms.
Clear = clear in the Terra or the Aqua MODIS pass on that date. Detection = a non-static VIIRS detection within 5 km on
the same day. Added on 8 December 2026 so the figures in the paper can be reproduced; it is not part of a preregistration.
Excess = event rate minus placebo rate; 95% interval from 2,000 block-bootstrap resamples (seed 0).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
pts = pd.read_csv(ROOT / "runs" / "events_gee" / "points_analysed.csv")
frames = [pd.read_csv(p, low_memory=False) for p in sorted((ROOT / "data" / "firms").glob("*.csv"))]
fires = pd.concat([f for f in frames if len(f)], ignore_index=True)
fires = fires[fires["bright_ti4"].notna() & (fires["type"] != 2)]


def day(s):
    return pd.to_datetime(s).values.astype("datetime64[D]").astype(np.int64)


fire_day = day(fires["acq_date"])
tree = BallTree(np.radians(fires[["latitude", "longitude"]].values), metric="haversine")
hits = tree.query_radius(np.radians(pts[["lat", "lon"]].values), r=5.0 / 6371.0)
det = np.array([bool(len(h)) and bool((fire_day[h] == d).any()) for h, d in zip(hits, day(pts["date"]))], dtype=float)

is_event = (pts["kind"] == "event").to_numpy()
blocks = pts["block_id"].unique()
index = {b: np.where(pts["block_id"].values == b)[0] for b in blocks}


def excess(mask):
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        i = np.concatenate([index[b] for b in rng.choice(blocks, len(blocks))])
        e, q = mask[i] & is_event[i], mask[i] & ~is_event[i]
        boot.append(det[i][e].mean() - det[i][q].mean())
    point = det[mask & is_event].mean() - det[mask & ~is_event].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return int((mask & is_event).sum()), 100 * point, 100 * lo, 100 * hi


clear = (pts["clear_any"] == 1).to_numpy()
cloudy = (pts["clear_any"] == 0).to_numpy()
low = (pts["cap_bin"] == "low").to_numpy()
for name, mask in [("clear, all", clear), ("cloudy, all", cloudy), ("clear, lowest capacity third", clear & low)]:
    n, point, lo, hi = excess(mask)
    print(f"{name}: {n} events, excess {point:+.1f} points ({lo:+.1f} to {hi:+.1f})")
