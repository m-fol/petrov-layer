"""Build alerts, labels and all lean-detector features for ONE fresh box. See PREREGISTRATION_detector_confirmation.md.

    python scripts/confirm_prepare.py --name zap --firms data/confirm_flat_zap --origin 32.00003,47.5

Writes data/confirm/<name>/{candidates,alerts,plus1,plus2,plus3}.csv. --firms is one flat folder with VIIRS_*.csv and MODIS_SP.csv covering 2021-01-01 to the end of the archive.
Runs the same scripts as the main data: build_candidates, label_preview, build_extra_features, build_annual_features, and the local WorldCover features.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--firms", required=True)
ap.add_argument("--origin", required=True)
a = ap.parse_args()
d = ROOT / "data" / "confirm" / a.name
d.mkdir(parents=True, exist_ok=True)
py = sys.executable


def run(*args):
    r = subprocess.run([py, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit(f"failed: {args[0]}")
    return r.stdout


run("data_pipeline/build_candidates.py", "--firms", a.firms, "--keep-from", "2022-03-01", "--origin", a.origin, "--out", d / "candidates.csv")
out = run("data_pipeline/label_preview.py", "--candidates", d / "candidates.csv", "--acled", "data/ucdp_ged.csv", "--out", d / "alerts.csv")
print([l for l in out.splitlines() if "wrote" in l or "5.0  " in l][:3])
run("scripts/build_extra_features.py", "--alerts", d / "alerts.csv", "--firms", a.firms, "--origin", a.origin, "--out", d / "plus1.csv")
run("scripts/build_annual_features.py", "--alerts", d / "alerts.csv", "--firms", a.firms, "--out", d / "plus2.csv")

# fire positions for the land-cover features
lon0, lat0 = [float(v) for v in a.origin.split(",")]
frames = [pd.read_csv(p, low_memory=False)[["latitude", "longitude", "acq_date", "acq_time"]] for p in sorted(Path(a.firms).glob("VIIRS*.csv"))]
det = pd.concat(frames, ignore_index=True).drop_duplicates()
det["cx"] = np.floor((det["longitude"] - lon0) / 0.05).astype(int)
det["cy"] = np.floor((det["latitude"] - lat0) / 0.05).astype(int)
m = det.groupby(["cx", "cy", "acq_date"]).agg(plon=("longitude", "mean"), plat=("latitude", "mean")).reset_index()
al = pd.read_csv(d / "alerts.csv", usecols=["alert_id", "date", "cx", "cy", "lon", "lat"])
j = al.merge(m, left_on=["cx", "cy", "date"], right_on=["cx", "cy", "acq_date"], how="left")
j["plon"], j["plat"] = j["plon"].fillna(j["lon"]), j["plat"].fillna(j["lat"])
j["dataset"], j["key"] = a.name, a.name + ":" + j["alert_id"].astype(str)
j[["key", "dataset", "alert_id", "plon", "plat"]].to_csv(d / "points.csv", index=False)
run("scripts/worldcover_local.py", "--points", d / "points.csv", "--out-dir", d / "wc")
(d / "wc" / f"{a.name}.csv").replace(d / "plus3.csv")
al = pd.read_csv(d / "alerts.csv")
print(f"{a.name}: {len(al)} labelled alerts, {int((al.label == 2).sum())} conflict-related, {int((al.label == 1).sum())} environmental, {int((al.label == 0).sum())} static; blocks {al.block_id.nunique()}")
