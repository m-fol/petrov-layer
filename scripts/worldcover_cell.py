"""Cell-level land cover from the local ESA WorldCover tiles, equivalent to the Earth Engine context features (cropland_frac, forest_frac, built_frac) of the paper's thermal-only baseline.
Used for the faithful-baseline check of the companion detector (exploratory; see PREREGISTRATION_detector_confirmation.md).

    python scripts/worldcover_cell.py       # main area and the three fresh boxes -> data/ctx_local/{main,zap,azov,mykolaiv}.csv

Share of valid pixels in the 0.05-degree cell around each alert's cell centre that are cropland (40), tree cover (10, 'forest') and built-up (50), from a 60 m block average.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
F = 6
SETS = {"main": "data/real_alerts_shape.csv", "zap": "data/confirm/zap/alerts.csv", "azov": "data/confirm/azov/alerts.csv", "mykolaiv": "data/confirm/mykolaiv/alerts.csv"}
CLASSES = {"built_frac_l": 50, "cropland_frac_l": 40, "forest_frac_l": 10}


def tile_name(lat, lon):
    return f"N{int(np.floor(lat / 3) * 3):02d}E{int(np.floor(lon / 3) * 3):03d}"


pts = []
for name, path in SETS.items():
    a = pd.read_csv(ROOT / path, usecols=["alert_id", "lon", "lat"])
    a["dataset"] = name
    pts.append(a)
pts = pd.concat(pts, ignore_index=True)
pts["tile"] = [tile_name(la, lo) for la, lo in zip(pts.lat, pts.lon)]
res = pd.DataFrame(index=pts.index, columns=list(CLASSES), dtype=float)
for tile, g in pts.groupby("tile"):
    path = ROOT / "data/worldcover" / f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
    if not path.exists():
        print(f"{tile}: no tile, {len(g)} points left empty (edge cells)", flush=True)
        continue
    with rasterio.open(path) as ds:
        H, W = ds.height, ds.width
        px, west, north = ds.transform.a, ds.transform.c, ds.transform.f
        sums = {k: np.zeros((H // F, W // F), np.uint16) for k in list(CLASSES) + ["valid"]}
        for r0 in range(0, H - H % F, 1200):
            nr = min(1200, H - H % F - r0)
            arr = ds.read(1, window=Window(0, r0, W - W % F, nr))
            blk = lambda m: m.reshape(nr // F, F, -1, F).sum((1, 3))  # noqa: E731
            for k, c in CLASSES.items():
                sums[k][r0 // F:(r0 + nr) // F] = blk(arr == c)
            sums["valid"][r0 // F:(r0 + nr) // F] = blk(arr > 0)
        print(f"{tile}: {len(g)} points", flush=True)
        half = 0.025 / (F * px)
        for i, r in zip(g.index, g.itertuples()):
            row, col = (north - r.lat) / (F * px), (r.lon - west) / (F * px)
            r0, r1 = max(int(row - half), 0), min(int(row + half) + 1, sums["valid"].shape[0])
            c0, c1 = max(int(col - half), 0), min(int(col + half) + 1, sums["valid"].shape[1])
            v = sums["valid"][r0:r1, c0:c1].sum()
            if v:
                for k in CLASSES:
                    res.loc[i, k] = sums[k][r0:r1, c0:c1].sum() / v
out = pd.concat([pts[["dataset", "alert_id"]], res], axis=1)
miss = out["built_frac_l"].isna()
print("missing:", int(miss.sum()), "of", len(out))
for k in list(CLASSES):
    out[k] = out[k].fillna(out.groupby("dataset")[k].transform("mean"))  # edge cells outside the tiles: dataset mean
print(out.groupby("dataset")[list(CLASSES)].mean().round(3).to_string())
(ROOT / "data/ctx_local").mkdir(exist_ok=True)
for name, sub in out.groupby("dataset"):
    sub.drop(columns="dataset").to_csv(ROOT / "data/ctx_local" / f"{name}.csv", index=False)
