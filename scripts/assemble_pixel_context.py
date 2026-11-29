"""Stage 2, last step: split the downloaded Earth Engine CSVs back into data/plus3/{main,forward,south,luhansk,south_fwd}.csv.

    python scripts/assemble_pixel_context.py            # reads data/plus3_gee/petrov_pixel_*.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
g = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "data/plus3_gee").glob("petrov_pixel_*.csv"))], ignore_index=True)
pts = pd.read_csv(ROOT / "data/plus3_points/all.csv")
m = pts.merge(g, on="key", how="left")
cols = ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"]
print("points:", len(pts), " with features:", int(m[cols[0]].notna().sum()), " missing:", int(m[cols[0]].isna().sum()))
(ROOT / "data/plus3").mkdir(exist_ok=True)
for name, sub in m.groupby("dataset"):
    sub[["alert_id"] + cols].to_csv(ROOT / "data/plus3" / f"{name}.csv", index=False)
    print(f"{name}: {len(sub)} alerts")
