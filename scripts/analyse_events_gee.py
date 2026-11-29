"""Blind sensor or no fire? Analysis of the event-level Earth Engine export.

    python scripts/analyse_events_gee.py --gee data/events/gee --out runs/events_gee

Needs data/events/event_points.csv (scripts/build_event_points.py), the exported petrov_events_*.csv files, the FIRMS
files in data/firms and runs/audit_events/events_with_audit.csv (scripts/audit_vs_events.py).

A. Mechanism. A VIIRS detection near an event could be missing because the sky was cloudy (the sensor was blind) or
   because nothing ignited. We split events and matched placebo dates by the MODIS cloud state ON THAT DATE, and by
   season and audit capacity. If detection excess is absent only when the sky was cloudy, the mechanism is visibility;
   if it is absent on clear days too, it is ignition.
B. A measured all-weather source. Radar (Sentinel-1) works through cloud. We measure how often a backscatter change
   above the rule threshold appears at an event beyond how often it appears at placebo dates; that excess is a
   measured p for the counterfactual in scripts/audit_counterfactual.py.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gee", default=str(ROOT / "data" / "events" / "gee"))
ap.add_argument("--points", default=str(ROOT / "data" / "events" / "event_points.csv"))
ap.add_argument("--out", required=True)
ap.add_argument("--radius-km", type=float, default=5.0)
ap.add_argument("--dvv-thr", type=float, default=1.0, help="radar change threshold (dB), as in the corroboration rule")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--mock", action="store_true", help="simulate the GEE columns (to test this script before the export exists)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
CELL, BLOCK = 0.05, 8

pts = pd.read_csv(a.points)
if a.mock:
    rng = np.random.default_rng(0)
    n = len(pts)
    pts["modis_terra_clear"] = rng.integers(0, 2, n).astype(float)
    pts["modis_aqua_clear"] = rng.integers(0, 2, n).astype(float)
    pts["s1_days_first"] = rng.choice([1, 2, 3, 5, 99], n, p=[.3, .3, .2, .15, .05])
    for c in ["s1_dvv_1km", "s1_dvh_1km", "s1_dvv_cell", "s1_dvh_cell"]:
        pts[c] = rng.normal(0, 0.6, n) + (pts.kind == "event") * rng.normal(0.2, 0.8, n)
else:
    files = sorted(glob.glob(str(Path(a.gee) / "petrov_events_*.csv")))
    if not files:
        raise SystemExit(f"no petrov_events_*.csv files in {a.gee}")
    ex = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"{len(ex)} exported points in {len(files)} files; {ex.point_id.nunique()} unique")
    pts = pts.merge(ex.drop_duplicates("point_id"), on="point_id", how="left")
    print(f"matched {pts.modis_terra_clear.notna().mean():.3f} with a MODIS terra value; "
          f"S1 change available for {pts.s1_dvv_1km.notna().mean():.3f}")

# ---- FIRMS detections (non-static VIIRS) at each point and date
frames = [pd.read_csv(p, low_memory=False) for p in sorted((ROOT / "data" / "firms").glob("*.csv"))]
allf = pd.concat([f for f in frames if len(f)], ignore_index=True)
lon0, lat0 = allf["longitude"].min(), allf["latitude"].min()
v = allf[allf["bright_ti4"].notna()]
v = v[v["type"] != 2].copy()
v["day"] = pd.to_datetime(v["acq_date"]).values.astype("datetime64[D]").astype(np.int64)
tree = BallTree(np.radians(v[["latitude", "longitude"]].values), metric="haversine")
vday = v["day"].values
hits = tree.query_radius(np.radians(pts[["lat", "lon"]].values), r=a.radius_km / 6371.0)
pday = pd.to_datetime(pts["date"]).values.astype("datetime64[D]").astype(np.int64)
pts["det"] = [bool(len(h)) and bool((np.abs(vday[h] - d) <= 1).any()) for h, d in zip(hits, pday)]

# ---- grouping variables
pts["date"] = pd.to_datetime(pts["date"])
pts["season"] = np.where(pts.date.dt.month.isin([11, 12, 1, 2]), "Nov-Feb", "Mar-Oct")
pts["cx"] = ((pts.lon - lon0) // CELL).astype(int)
pts["cy"] = ((pts.lat - lat0) // CELL).astype(int)
pts["block_id"] = (pts.cx // BLOCK) * 1000 + (pts.cy // BLOCK)
pts["clear"] = np.where(pts.modis_terra_clear.isna(), np.nan, pts.modis_terra_clear)
pts["clear_any"] = np.where(pts.modis_terra_clear.isna() & pts.modis_aqua_clear.isna(), np.nan,
                            np.fmax(pts.modis_terra_clear.fillna(0), pts.modis_aqua_clear.fillna(0)))
ev = pd.read_csv(ROOT / "runs" / "audit_events" / "events_with_audit.csv")[["id", "capacity"]].rename(columns={"id": "event_id"})
pts = pts.merge(ev, on="event_id", how="left")
cuts = pts[pts.kind == "event"].capacity.quantile([1 / 3, 2 / 3]).values
pts["cap_bin"] = np.where(pts.capacity < cuts[0], "low", np.where(pts.capacity < cuts[1], "mid", "high"))
v1 = pts[["s1_dvv_1km", "s1_dvh_1km"]].abs().max(axis=1, skipna=True).where(pts.s1_dvv_1km.notna())
vc = pts[["s1_dvv_cell", "s1_dvh_cell"]].abs().max(axis=1, skipna=True).where(pts.s1_dvv_cell.notna())
pts["radar_valid"] = (pts.s1_days_first <= 6) & v1.notna()
pts["radar_flag_1km"] = pts.radar_valid & (v1 > a.dvv_thr)
pts["radar_flag_cell"] = pts.radar_valid & (vc > a.dvv_thr)
pts["thermal_or_radar"] = pts.det | pts.radar_flag_1km
pts.to_csv(out / "points_analysed.csv", index=False)

# ---- cluster bootstrap over blocks: excess = mean(event) - mean(placebo) within a subset
ub = pts.block_id.unique()
idx = {b: np.where(pts.block_id.values == b)[0] for b in ub}
rng = np.random.default_rng(0)
draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
is_ev = (pts.kind == "event").to_numpy()


def excess(flag, mask, extra_denominator=None):
    """event rate, placebo rate and excess within mask, with block-bootstrap interval. flag is a boolean array."""
    f = np.asarray(flag, dtype=float)
    m = np.asarray(mask)

    def stat(i):
        mi = m[i]
        e, p = mi & is_ev[i], mi & ~is_ev[i]
        if e.sum() < 5 or p.sum() < 5:
            return np.nan
        return f[i][e].mean() - f[i][p].mean()

    e, p = m & is_ev, m & ~is_ev
    bt = np.array([stat(i) for i in draws])
    bt = bt[~np.isnan(bt)]
    return {"events": int(e.sum()), "placebo": int(p.sum()), "event_rate": f[e].mean() if e.any() else np.nan,
            "placebo_rate": f[p].mean() if p.any() else np.nan,
            "excess": (f[e].mean() - f[p].mean()) if e.any() and p.any() else np.nan,
            "lo": float(np.percentile(bt, 2.5)) if len(bt) else np.nan, "hi": float(np.percentile(bt, 97.5)) if len(bt) else np.nan}


rows = []
known = pts.clear.notna().to_numpy()
for season in ["all", "Mar-Oct", "Nov-Feb"]:
    sm = np.ones(len(pts), bool) if season == "all" else (pts.season == season).to_numpy()
    for state, sv in [("clear sky", 1.0), ("cloudy", 0.0)]:
        rows.append({"analysis": "A: detection vs sky state", "season": season, "sky": state, **excess(pts.det, sm & known & (pts.clear == sv).to_numpy())})
for cb in ["low", "mid", "high"]:
    cm = (pts.cap_bin == cb).to_numpy()
    for state, sv in [("clear sky", 1.0), ("cloudy", 0.0)]:
        rows.append({"analysis": "A: detection vs sky state", "season": f"capacity {cb}", "sky": state,
                     **excess(pts.det, cm & known & (pts.clear == sv).to_numpy())})
resA = pd.DataFrame(rows)
resA.to_csv(out / "mechanism.csv", index=False)

rows = []
allm = np.ones(len(pts), bool)
for name, flag in [("Radar change (1 km)", pts.radar_flag_1km), ("Radar change (cell)", pts.radar_flag_cell),
                   ("VIIRS detection", pts.det), ("VIIRS or radar (1 km)", pts.thermal_or_radar)]:
    for grp, gm in [("all", allm), ("capacity low", (pts.cap_bin == "low").to_numpy()),
                    ("capacity high", (pts.cap_bin == "high").to_numpy()),
                    ("cloudy day", known & (pts.clear == 0).to_numpy()), ("clear day", known & (pts.clear == 1).to_numpy())]:
        rows.append({"source": name, "group": grp, **excess(flag, gm)})
resB = pd.DataFrame(rows)
resB.to_csv(out / "radar_p.csv", index=False)
rv = pts.radar_valid.groupby(pts.kind).mean()
pd.set_option("display.width", 230)
print("\nA. Does the detection excess disappear only under cloud?")
print(resA.round(3).to_string(index=False))
print("\nB. Measured excess probability of each source (event minus placebo)")
print(resB.round(3).to_string(index=False))
print("\nradar acquisition within 6 days available for", rv.round(3).to_dict())

# ---- counterfactual with the MEASURED radar excess as p
cap = capacity_table(pd.read_csv(ROOT / "data" / "real_cell_month_obs.csv"))
p_r = float(resB[(resB.source == "Radar change (1 km)") & (resB.group == "all")].excess.iloc[0])
print(f"\ncounterfactual: blind share {float((cap.capacity < 2).mean()):.3f} as measured; "
      f"with one added source of measured excess p={p_r:.3f}: {float((cap.capacity + p_r < 2).mean()):.3f}")
