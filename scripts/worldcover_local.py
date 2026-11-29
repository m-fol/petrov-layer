"""Stage 2 without Earth Engine: land-cover context at each fire position from the ESA WorldCover v200 (2021) 10 m tiles.
See PREREGISTRATION_detector_round2.md (feature group F4).

    python scripts/worldcover_local.py     # reads data/worldcover/*.tif and data/plus3_points/all.csv, writes data/plus3/{dataset}.csv

Per point: share of built-up (class 50), cropland (40), tree cover (10) and grass or shrub (30, 20) within 500 m (read at 10 m), and share of built-up
within 2 km and within 5 km (from a 60 m block average of the built-up mask). Shares are over pixels with a valid class (> 0).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data" / "worldcover"
F = 6                    # block factor for the coarse built-up map: 6 x 10 m = 60 m
M_PER_DEG = 111320.0


def tile_name(lat, lon):
    return f"N{int(np.floor(lat / 3) * 3):02d}E{int(np.floor(lon / 3) * 3):03d}"


def coarse_built(ds):
    H, W = ds.height, ds.width
    bsum = np.zeros((H // F, W // F), np.uint16)
    vsum = np.zeros((H // F, W // F), np.uint16)
    step = 1200
    for r0 in range(0, H - H % F, step):
        nr = min(step, H - H % F - r0)
        a = ds.read(1, window=Window(0, r0, W - W % F, nr))
        bsum[r0 // F:(r0 + nr) // F] = (a == 50).reshape(nr // F, F, -1, F).sum((1, 3))
        vsum[r0 // F:(r0 + nr) // F] = (a > 0).reshape(nr // F, F, -1, F).sum((1, 3))
    return bsum, vsum


def ellipse_share(bsum, vsum, row, col, ry, rx):
    r0, r1 = max(int(row - ry), 0), min(int(row + ry) + 1, bsum.shape[0])
    c0, c1 = max(int(col - rx), 0), min(int(col + rx) + 1, bsum.shape[1])
    if r1 <= r0 or c1 <= c0:
        return np.nan
    ii, jj = np.mgrid[r0:r1, c0:c1]
    m = ((ii - row) / ry) ** 2 + ((jj - col) / rx) ** 2 <= 1.0
    v = vsum[r0:r1, c0:c1][m].sum()
    return float(bsum[r0:r1, c0:c1][m].sum() / v) if v else np.nan


import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--points", default="data/plus3_points/all.csv")
_ap.add_argument("--out-dir", default="data/plus3")
_a = _ap.parse_args()
pts = pd.read_csv(ROOT / _a.points)
pts["tile"] = [tile_name(la, lo) for la, lo in zip(pts.plat, pts.plon)]
cols = ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"]
res = pd.DataFrame(index=pts.index, columns=cols, dtype=float)
for tile, g in pts.groupby("tile"):
    path = TILES / f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
    with rasterio.open(path) as ds:
        px = ds.transform.a                      # degrees per pixel (east-west)
        west, north = ds.transform.c, ds.transform.f
        bsum, vsum = coarse_built(ds)
        print(f"{tile}: {len(g)} points, tile {ds.width}x{ds.height}", flush=True)
        for i, r in zip(g.index, g.itertuples()):
            lat, lon = r.plat, r.plon
            cosl = np.cos(np.radians(lat))
            row, col = (north - lat) / px, (lon - west) / px
            hy, hx = 500 / (M_PER_DEG * px), 500 / (M_PER_DEG * cosl * px)
            w = Window(int(col - hx), int(row - hy), int(2 * hx) + 1, int(2 * hy) + 1)
            a = ds.read(1, window=w, boundless=True, fill_value=0)
            yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
            m = (((yy - (a.shape[0] - 1) / 2) / hy) ** 2 + ((xx - (a.shape[1] - 1) / 2) / hx) ** 2 <= 1.0) & (a > 0)
            n = m.sum()
            if n:
                v = a[m]
                res.loc[i, ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500"]] = [(v == 50).mean(), (v == 40).mean(), (v == 10).mean(), ((v == 30) | (v == 20)).mean()]
            for name, rad in (("wc_built_2km", 2000), ("wc_built_5km", 5000)):
                ry = rad / (M_PER_DEG * px * F)
                rx = rad / (M_PER_DEG * cosl * px * F)
                res.loc[i, name] = ellipse_share(bsum, vsum, row / F, col / F, ry, rx)
out = pd.concat([pts[["key", "dataset", "alert_id"]], res], axis=1)
print("points:", len(out), "missing:", int(out[cols[0]].isna().sum()))
print(out[cols].describe().loc[["mean", "50%", "max"]].round(3).to_string())
(ROOT / _a.out_dir).mkdir(parents=True, exist_ok=True)
for name, sub in out.groupby("dataset"):
    sub[["alert_id"] + cols].to_csv(ROOT / _a.out_dir / f"{name}.csv", index=False)
    print(f"{name}: {len(sub)} alerts")
