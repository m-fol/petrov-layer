"""Step 2 - aggregate FIRMS detections into candidate alerts (grid cell x day).

    python data_pipeline/build_candidates.py --firms data/firms --cell 0.05 --out data/candidates.csv

Reads every CSV in --firms (API output or unzipped archive files; VIIRS and
MODIS are recognised by their columns). Writes one row per cell-day with at
least one detection, carrying the thermal features from petrov/schema.py plus
FIRMS `type` statistics used later for weak labelling.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--firms", default="data/firms")
ap.add_argument("--cell", type=float, default=0.05, help="grid cell size in degrees (~5 km)")
ap.add_argument("--block", type=int, default=8, help="cells per spatial-CV block side")
ap.add_argument("--out", default="data/candidates.csv")
ap.add_argument("--keep-from", default=None,
                help="drop candidates before this date (YYYY-MM-DD) AFTER persistence is computed. "
                     "Download FIRMS from 30 days earlier than the study start and set this to the "
                     "study start, otherwise the first month's 'persistence' is biased low.")
ap.add_argument("--origin", default=None,
                help="lon0,lat0 of the grid origin. Pass the main-area values when building a later period so that cell and block ids match")
ap.add_argument("--allow-missing-type", action="store_true",
                help="proceed even though the FIRMS `type` column is missing (labels will be unusable)")
a = ap.parse_args()

frames = []
for p in sorted(Path(a.firms).glob("*.csv")):
    d = pd.read_csv(p, low_memory=False)
    if d.empty:
        continue
    inst = d["instrument"].astype(str).str.upper() if "instrument" in d else pd.Series(
        "VIIRS" if "bright_ti4" in d else "MODIS", index=d.index)
    d["instr"] = np.where(inst.str.contains("MODIS"), "MODIS", "VIIRS")
    frames.append(d)
    print(f"read {p.name}: {len(d)} rows")
det = pd.concat(frames, ignore_index=True)
det = det.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time", "instr"])
det["date"] = pd.to_datetime(det["acq_date"]).dt.strftime("%Y-%m-%d")

# confidence: VIIRS uses l/n/h (or low/nominal/high); MODIS uses 0-100
conf = det["confidence"].astype(str).str.lower().str[0]
modis_conf = pd.to_numeric(det["confidence"], errors="coerce")
det["conf_high"] = np.where(det["instr"] == "MODIS", modis_conf >= 80, conf == "h")
det["night"] = det["daynight"].astype(str).str.upper().eq("N")
det["type"] = pd.to_numeric(det.get("type", np.nan), errors="coerce")
_vt = det.loc[det.instr == "VIIRS", "type"]
print("VIIRS FIRMS `type` values (0 veg fire, 2 static source, 3 offshore):", _vt.value_counts(dropna=False).to_dict())
if _vt.isna().mean() > 0.5 and not a.allow_missing_type:
    raise SystemExit("More than half of the VIIRS rows have no FIRMS `type`. assemble.py would then label "
                     "almost everything 'environmental fire'. Use standard-processing ARCHIVE files that "
                     "include `type` (see TRAINING_GUIDE 2.2), or pass --allow-missing-type for a dry run.")

lon0, lat0 = det["longitude"].min(), det["latitude"].min()
if a.origin:
    lon0, lat0 = (float(x) for x in a.origin.split(","))
det["cx"] = ((det["longitude"] - lon0) // a.cell).astype(int)
det["cy"] = ((det["latitude"] - lat0) // a.cell).astype(int)
det["cell_id"] = det["cx"] * 10000 + det["cy"]

v = det[det.instr == "VIIRS"]
m = det[det.instr == "MODIS"]
g = v.groupby(["cell_id", "date"])
cand = pd.DataFrame({
    "viirs_count": g.size(),
    "viirs_frp_sum": g["frp"].sum(),
    "viirs_frp_max": g["frp"].max(),
    "viirs_night_frac": g["night"].mean(),
    "viirs_conf_high_frac": g["conf_high"].mean(),
    "firms_type_static_frac": g["type"].apply(lambda t: (t == 2).mean() if t.notna().any() else np.nan),
    "firms_type_veg_frac": g["type"].apply(lambda t: (t == 0).mean() if t.notna().any() else np.nan),
    "cx": g["cx"].first(), "cy": g["cy"].first(),
}).reset_index()
mc = m.groupby(["cell_id", "date"]).size().rename("modis_count")
cand = cand.merge(mc, on=["cell_id", "date"], how="left").fillna({"modis_count": 0})

# satellites contributing on that day (proxy for number of overpasses with data)
sat_col = "satellite" if "satellite" in v else "source"
ov = v.groupby("date")[sat_col].nunique().rename("viirs_overpasses")
cand = cand.merge(ov, on="date", how="left")

# persistence: share of the previous 30 days with any VIIRS detection in the cell
cand["d"] = pd.to_datetime(cand["date"])
cand = cand.sort_values(["cell_id", "d"])
pers = []
for _, grp in cand.groupby("cell_id"):
    days = grp["d"].values.astype("datetime64[D]").astype(np.int64)
    left = np.searchsorted(days, days - 30, side="left")
    pers.append(pd.Series((np.arange(len(days)) - left) / 30.0, index=grp.index))
cand["viirs_persist_30d"] = pd.concat(pers).clip(0, 1)

# ---- thermal-shape features (all CAUSAL: same day or earlier, never future days) ----
# Intended contrast: a compact, short-lived burst vs a broad, multi-day agricultural burn.
v = v.assign(_lat_km=v["latitude"] * 111.0, _lon_km=v["longitude"] * 111.0 * np.cos(np.radians(v["latitude"])))
sp = v.groupby(["cell_id", "date"]).agg(vx=("_lon_km", "var"), vy=("_lat_km", "var"))
sp["viirs_spread_km"] = np.sqrt(sp[["vx", "vy"]].fillna(0).sum(axis=1))   # rms spread of same-day detections
cand = cand.merge(sp[["viirs_spread_km"]].reset_index(), on=["cell_id", "date"], how="left")
cand["viirs_frp_mean"] = cand["viirs_frp_sum"] / cand["viirs_count"]
day_i = cand["d"].values.astype("datetime64[D]").astype(np.int64)
cnt = dict(zip(zip(cand["cell_id"], day_i), cand["viirs_count"]))
cand["viirs_prev3_count"] = [sum(cnt.get((c, d - k), 0) for k in (1, 2, 3)) for c, d in zip(cand["cell_id"], day_i)]
run = []
for c, d in zip(cand["cell_id"], day_i):
    n = 1
    while (c, d - n) in cnt:
        n += 1
    run.append(n)
cand["viirs_run_days"] = run                                   # consecutive days with detections, ending today
cells_day = set(zip(cand["cx"], cand["cy"], day_i))
cand["viirs_nbr_cells"] = [sum((x + dx, y + dy, d) in cells_day for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
                           for x, y, d in zip(cand["cx"], cand["cy"], day_i)]

cand["lon"] = lon0 + (cand["cx"] + 0.5) * a.cell
cand["lat"] = lat0 + (cand["cy"] + 0.5) * a.cell
cand["block_id"] = (cand["cx"] // a.block) * 1000 + (cand["cy"] // a.block)
cand["alert_id"] = "FIRMS-" + cand["cell_id"].astype(str) + "-" + cand["date"].str.replace("-", "")
cand["cell_size_deg"] = a.cell
cand = cand.drop(columns=["d"])
if a.keep_from:
    n0 = len(cand)
    cand = cand[cand["date"] >= a.keep_from].reset_index(drop=True)
    print(f"--keep-from {a.keep_from}: dropped {n0 - len(cand)} lead-in candidates")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cand.to_csv(a.out, index=False)
print(f"wrote {a.out}: {len(cand)} candidate alerts in {cand.cell_id.nunique()} cells, "
      f"{cand.date.min()} .. {cand.date.max()}")
