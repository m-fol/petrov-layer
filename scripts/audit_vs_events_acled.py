"""Event-centred test of the observability audit, using precise ACLED events (Battles, Explosions/Remote violence); see PREREGISTRATION_acled.md.

    python scripts/audit_vs_events_acled.py --out runs/acled_audit_main

For every precisely located, exact-day UCDP event inside the study box and period, did FIRMS record a (non-static)
VIIRS detection within R km and +-1 day? Does that detection rate fall where the audit says the sensors were blind?
Each event is compared with placebo dates at the same place (shifted by +-14, 21 and 28 days), which controls for
fire activity and season at that location. Audit values are taken at 8x8-cell block x month level, because the
cell-level table only covers cells that had at least one alert.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--radius-km", type=float, default=5.0)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--start", default="2022-03-01")
ap.add_argument("--end", default="2024-02-29")
ap.add_argument("--firms", default="data/firms")
ap.add_argument("--obs", default="data/real_cell_month_obs.csv")
ap.add_argument("--cuts", default=None, help="fixed capacity cut points low,high (e.g. 2.14,2.69 from the main period)")
ap.add_argument("--origin", default=None, help="lon0,lat0 grid origin of the main area (needed to match cell ids of a later period)")
ap.add_argument("--restrict-placebo", action="store_true", help="keep only events whose placebo dates all lie inside the FIRMS coverage")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
BOX = (35.0, 47.5, 38.5, 50.0)
START, END = a.start, a.end
CELL, BLOCK = 0.05, 8

# ---- FIRMS VIIRS detections (non-static), and the cell origin used by build_candidates
frames = [pd.read_csv(p, low_memory=False) for p in sorted((ROOT / a.firms).glob("*.csv"))]
frames = [f for f in frames if len(f)]
allf = pd.concat(frames, ignore_index=True)
lon0, lat0 = allf["longitude"].min(), allf["latitude"].min()
if a.origin:
    lon0, lat0 = (float(x) for x in a.origin.split(","))
v = allf[allf["bright_ti4"].notna()] if "bright_ti4" in allf else allf
v = v[(v["type"] != 2)].copy()
v["day"] = pd.to_datetime(v["acq_date"]).values.astype("datetime64[D]").astype(np.int64)
tree = BallTree(np.radians(v[["latitude", "longitude"]].values), metric="haversine")
vday = v["day"].values
print(f"{len(v)} non-static VIIRS detections")

# ---- UCDP events
g = pd.read_csv(ROOT / "data" / "acled" / "events_usable.csv", parse_dates=["day"]).rename(columns={"day": "date"})
g = g[g["precise"] & g["main_type"]].copy()   # precise (geo and time precision 1) Battles and Explosions/Remote violence events
g = g[(g.date >= START) & (g.date <= END) & g.longitude.between(BOX[0], BOX[2]) & g.latitude.between(BOX[1], BOX[3])]
g["day"] = g["date"].values.astype("datetime64[D]").astype(np.int64)
g["month"] = g["date"].dt.strftime("%Y-%m")
if a.restrict_placebo:
    _c0, _c1 = int(pd.Timestamp(allf.acq_date.min()).to_datetime64().astype("datetime64[D]").astype(np.int64)), int(pd.Timestamp(allf.acq_date.max()).to_datetime64().astype("datetime64[D]").astype(np.int64))
    g = g[(g.day - 28 >= _c0) & (g.day + 28 <= _c1)].copy()
    print(f"restricted to {len(g)} events with all placebo dates inside the FIRMS coverage")
g["cx"] = ((g.longitude - lon0) // CELL).astype(int)
g["cy"] = ((g.latitude - lat0) // CELL).astype(int)
g["block_id"] = (g.cx // BLOCK) * 1000 + (g.cy // BLOCK)
print(f"{len(g)} precise ACLED events in the study box and period")

R = a.radius_km / 6371.0
hits = tree.query_radius(np.radians(g[["latitude", "longitude"]].values), r=R)


def detected(day_shift):
    d = g["day"].values + day_shift
    return np.array([bool(len(h)) and bool((np.abs(vday[h] - dd) <= 1).any()) for h, dd in zip(hits, d)])


g["det_event"] = detected(0)
shifts = [-28, -21, -14, 14, 21, 28]
g["det_placebo"] = np.mean([detected(s) for s in shifts], axis=0)

# ---- audit at block x month
cap = capacity_table(pd.read_csv(ROOT / a.obs))
cap["cx"], cap["cy"] = cap.cell_id // 10000, cap.cell_id % 10000
cap["block_id"] = (cap.cx // BLOCK) * 1000 + (cap.cy // BLOCK)
bm = cap.groupby(["block_id", "month"]).agg(capacity=("capacity", "mean"), p_thermal=("p_thermal", "mean"),
                                            p_optical=("p_optical", "mean"), n_cells=("cell_id", "size")).reset_index()
g = g.merge(bm, on=["block_id", "month"], how="left")
print(f"events matched to a block-month audit value: {g.capacity.notna().mean():.3f}")
g = g.dropna(subset=["capacity"])
g.to_csv(out / "events_with_audit.csv", index=False)

rows = []
rng = np.random.default_rng(0)
ub = g.block_id.unique()
idx = {b: np.where(g.block_id.values == b)[0] for b in ub}
draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]


def summarise(label, mask):
    sub = g[mask]
    m = mask.to_numpy() if hasattr(mask, "to_numpy") else mask
    ex = (g.det_event.astype(float) - g.det_placebo).to_numpy()
    bt = [ex[i][m[i]].mean() for i in draws if m[i].sum() > 5]
    rows.append({"group": label, "events": len(sub), "detect_event": sub.det_event.mean(), "detect_placebo": sub.det_placebo.mean(),
                 "excess": sub.det_event.mean() - sub.det_placebo.mean(),
                 "excess_lo": float(np.percentile(bt, 2.5)), "excess_hi": float(np.percentile(bt, 97.5)),
                 "mean_capacity": sub.capacity.mean(), "mean_p_thermal": sub.p_thermal.mean()})


cuts = np.array([float(x) for x in a.cuts.split(",")]) if a.cuts else g.capacity.quantile([1 / 3, 2 / 3]).values
summarise("all events", g.capacity.notna())
summarise(f"capacity low (<{cuts[0]:.2f})", g.capacity < cuts[0])
summarise(f"capacity mid ({cuts[0]:.2f}-{cuts[1]:.2f})", (g.capacity >= cuts[0]) & (g.capacity < cuts[1]))
summarise(f"capacity high (>{cuts[1]:.2f})", g.capacity >= cuts[1])
tc = g.p_thermal.quantile([1 / 3, 2 / 3]).values
summarise(f"thermal clear-night share low (<{tc[0]:.2f})", g.p_thermal < tc[0])
summarise(f"thermal clear-night share high (>{tc[1]:.2f})", g.p_thermal >= tc[1])
m = g.date.dt.month
summarise("Nov-Feb", m.isin([11, 12, 1, 2]))
summarise("Mar-Oct", ~m.isin([11, 12, 1, 2]))
res = pd.DataFrame(rows)
res.to_csv(out / "audit_vs_events.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))

# monthly view: event detection rate vs the month's blind share
cm = capacity_table(pd.read_csv(ROOT / a.obs))
share = cm.groupby("month").capacity.apply(lambda x: (x < 2).mean()).rename("blind_share")
mo = g.groupby("month").agg(events=("det_event", "size"), det=("det_event", "mean"), plc=("det_placebo", "mean")).join(share)
mo["excess"] = mo.det - mo.plc
from scipy.stats import spearmanr  # noqa: E402
big = mo[mo.events >= 20]
print(f"months with >=20 events: {len(big)}; Spearman(blind share, detection rate) = "
      f"{spearmanr(big.blind_share, big.det)[0]:.2f} (p={spearmanr(big.blind_share, big.det)[1]:.3f}); "
      f"with excess over placebo: {spearmanr(big.blind_share, big.excess)[0]:.2f}")
mo.to_csv(out / "monthly.csv")
