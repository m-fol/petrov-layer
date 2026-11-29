"""Does the event-detection pattern replicate in another area? UCDP events vs FIRMS detections vs placebo dates.

    python scripts/events_replication.py --name main  --box 35.0,47.5,38.5,50.0 --firms data/firms     --out runs/events_rep
    python scripts/events_replication.py --name south --box 32.0,45.8,36.0,47.5 --firms data/zap/firms --out runs/events_rep

For each precisely located, exact-day UCDP event in the box we ask whether a non-static VIIRS detection lies within R km and
+-1 day (and, separately, on the same day), and compare with placebo dates at the same place (shifted by +-14, 21, 28 days).
Only events whose placebo dates all fall inside the FIRMS coverage are used. Intervals resample 8x8-cell blocks.
No audit values are available for an area without an observability export, so we split by season.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--box", required=True, help="lon_min,lat_min,lon_max,lat_max")
ap.add_argument("--firms", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--radius-km", type=float, default=5.0)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
BOX = [float(x) for x in a.box.split(",")]
START, END = pd.Timestamp("2022-03-01"), pd.Timestamp("2024-02-29")
SHIFTS = [-28, -21, -14, 14, 21, 28]
CELL, BLOCK = 0.05, 8

frames = [pd.read_csv(p, low_memory=False) for p in sorted((ROOT / a.firms).glob("*.csv"))]
allf = pd.concat([f for f in frames if len(f)], ignore_index=True)
lon0, lat0 = allf.longitude.min(), allf.latitude.min()
v = allf[allf.bright_ti4.notna()]
v = v[v.type != 2].copy()
v["day"] = pd.to_datetime(v.acq_date).values.astype("datetime64[D]").astype(np.int64)
cov0 = int(pd.Timestamp(allf.acq_date.min()).to_datetime64().astype("datetime64[D]").astype(np.int64))
cov1 = int(pd.Timestamp(allf.acq_date.max()).to_datetime64().astype("datetime64[D]").astype(np.int64))
tree = BallTree(np.radians(v[["latitude", "longitude"]].values), metric="haversine")
vday = v.day.values

g = pd.read_csv(ROOT / "data" / "ucdp_ged.csv", low_memory=False)
g = g[g.country.str.contains("Ukraine") & (g.date_prec == 1) & (g.where_prec == 1)].copy()
g["date"] = pd.to_datetime(g.date_start)
g = g[(g.date >= START) & (g.date <= END) & g.longitude.between(BOX[0], BOX[2]) & g.latitude.between(BOX[1], BOX[3])]
g["day"] = g.date.values.astype("datetime64[D]").astype(np.int64)
ok = (g.day + min(SHIFTS) >= cov0) & (g.day + max(SHIFTS) <= cov1)
print(f"[{a.name}] {len(g)} precise exact-day events; {int(ok.sum())} with all placebo dates inside FIRMS coverage")
g = g[ok].reset_index(drop=True)
g["cx"] = ((g.longitude - lon0) // CELL).astype(int)
g["cy"] = ((g.latitude - lat0) // CELL).astype(int)
g["block_id"] = (g.cx // BLOCK) * 1000 + (g.cy // BLOCK)
hits = tree.query_radius(np.radians(g[["latitude", "longitude"]].values), r=a.radius_km / 6371.0)


def det(shift, window):
    d = g.day.values + shift
    return np.array([bool(len(h)) and bool((np.abs(vday[h] - dd) <= window).any()) for h, dd in zip(hits, d)])


for w, tag in [(1, "w1"), (0, "w0")]:
    g[f"ev_{tag}"] = det(0, w)
    g[f"pl_{tag}"] = np.mean([det(s, w) for s in SHIFTS], axis=0)
ub = g.block_id.unique()
idx = {b: np.where(g.block_id.values == b)[0] for b in ub}
rng = np.random.default_rng(0)
draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
m = g.date.dt.month
groups = {"all events": np.ones(len(g), bool), "Mar-Oct": ~m.isin([11, 12, 1, 2]).to_numpy(), "Nov-Feb": m.isin([11, 12, 1, 2]).to_numpy(),
          "Jun-Sep": m.isin([6, 7, 8, 9]).to_numpy()}
rows = []
for tag, label in [("w1", "+-1 day"), ("w0", "same day")]:
    ex = (g[f"ev_{tag}"].astype(float) - g[f"pl_{tag}"]).to_numpy()
    for name, mask in groups.items():
        bt = [ex[i][mask[i]].mean() for i in draws if mask[i].sum() > 5]
        rows.append({"area": a.name, "window": label, "group": name, "events": int(mask.sum()),
                     "detected": g[f"ev_{tag}"][mask].mean(), "placebo": g[f"pl_{tag}"][mask].mean(),
                     "excess": ex[mask].mean(), "lo": float(np.percentile(bt, 2.5)), "hi": float(np.percentile(bt, 97.5))})
res = pd.DataFrame(rows)
res.to_csv(out / f"replication_{a.name}.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
mo = g.assign(month=g.date.dt.strftime("%Y-%m")).groupby("month").agg(events=("ev_w1", "size"), detected=("ev_w1", "mean"), placebo=("pl_w1", "mean"))
mo.to_csv(out / f"monthly_{a.name}.csv")
