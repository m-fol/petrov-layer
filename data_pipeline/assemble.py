"""Step 4 - join FIRMS candidates + GEE features + ACLED weak labels into the model table.

    python data_pipeline/assemble.py --candidates data/candidates.csv --gee data/gee \
        --acled data/acled_ukraine.csv --out data/real_alerts.csv

ACLED: create a (free, research) account at https://acleddata.com, use the
Data Export Tool to download events for your country and period as CSV, and
save it as data/acled_<country>.csv. Do not redistribute the raw ACLED file;
cite it as their terms require.

WEAK LABELS - read this before you write the paper.
  conflict_related   : an ACLED "Explosions/Remote violence" or "Battles" event
                       with geo_precision <= 2 lies within --r-conflict km and
                       +/- --dt-conflict days of the alert.
  static_or_artefact : FIRMS archive `type` says "other static land source" for
                       the majority of detections (industrial flares, plants).
  environmental_fire : FIRMS says "presumed vegetation fire" AND no ACLED
                       conflict event within --r-clear km and +/- --dt-clear days.
  otherwise          : unlabelled (kept in a separate file, used for the audit,
                       never for training or scoring).
"Conflict-related" therefore means *co-located with a reported conflict
event*, not "caused by". ACLED under-reports in some places and periods, so
labels are noisy and their errors are not random. Say so, and show results
for at least two radii (sensitivity analysis).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import load_acled, weak_labels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--candidates", default="data/candidates.csv")
ap.add_argument("--gee", default="data/gee", help="folder with petrov_alerts_*.csv and petrov_obs_*.csv")
ap.add_argument("--acled", required=True)
ap.add_argument("--conflict-prec", type=int, default=1, help="max location-precision code for conflict POSITIVES (1 = specific place); the clear-window exclusion always uses precision <= 2")
ap.add_argument("--r-conflict", type=float, default=5.0)
ap.add_argument("--dt-conflict", type=int, default=1)
ap.add_argument("--r-clear", type=float, default=25.0)
ap.add_argument("--dt-clear", type=int, default=3)
ap.add_argument("--out", default="data/real_alerts.csv")
a = ap.parse_args()

cand = pd.read_csv(a.candidates)
gee_files = sorted(Path(a.gee).glob("petrov_alerts_*.csv"))
assert gee_files, f"no petrov_alerts_*.csv in {a.gee}"
gee = pd.concat([pd.read_csv(p) for p in gee_files], ignore_index=True)
gee = gee.drop(columns=[c for c in ["system:index", ".geo"] if c in gee]).drop_duplicates("alert_id")
df = cand.merge(gee, on="alert_id", how="inner")
print(f"candidates {len(cand)}, with GEE features {len(df)}")

# ---- weather, derived exactly as in the synthetic generator --------------
t = df["t2m_max_k"] - 273.15
td = df["td2m_k"] - 273.15
df["t2m_max"] = t
df["rh_min"] = (100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))).clip(1, 100)
df["wind_max"] = np.hypot(df["u10_max"], df["v10_max"])
df["precip_7d"] = df["precip_7d_m"] * 1000.0
df["fwi_proxy"] = 1 / (1 + np.exp(-((t - 20) / 5 + (40 - df["rh_min"]) / 15 + (df["wind_max"] - 5) / 4
                                    - df["precip_7d"] / 12 - (df["soil_moisture"] - 0.25) * 8)))
doy = pd.to_datetime(df["date"]).dt.dayofyear
df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
for c in ["cropland_frac", "forest_frac", "built_frac"]:
    df[c] = df[c].fillna(0.0)

# ---- availability: same definitions as the synthetic data ---------------
df["avail_thermal"] = 1
df["avail_optical"] = ((df["s2_days_since_clear"] <= 10) & (df["s2_cloud_frac"] <= 0.5)
                       & df["s2_dnbr"].notna()).astype(int)
df["avail_radar"] = ((df["s1_days_since_obs"] <= 6) & df["s1_dvv"].notna()).astype(int)
df["avail_atmos"] = df["s5p_co_anom"].notna().astype(int)
df.loc[df.avail_optical == 0, ["s2_dnbr", "s2_dndvi"]] = np.nan
df.loc[df.avail_radar == 0, ["s1_dvv", "s1_dvh"]] = np.nan
df["viirs_overpasses"] = df["viirs_overpasses"].fillna(2)

# ---- ACLED weak labels (definition lives in labels.py, shared with label_preview.py) ----
ac = load_acled(a.acled)
df["label"], df["label_rule"] = weak_labels(df, ac, a.r_conflict, a.dt_conflict, a.r_clear, a.dt_clear, a.conflict_prec)
df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

out = Path(a.out)
lab, unl = df[df.label >= 0], df[df.label < 0]
lab.to_csv(out, index=False)
unl.to_csv(out.with_name(out.stem + "_unlabelled.csv"), index=False)
print(f"labelled {len(lab)} -> {out}   unlabelled {len(unl)}")
print(lab["label"].value_counts().rename({0: "static_or_artefact", 1: "environmental_fire",
                                           2: "conflict_related"}).to_string())
print("availability:", {c: round(lab[c].mean(), 3) for c in lab if c.startswith("avail_")})

obs_files = sorted(Path(a.gee).glob("petrov_obs_*.csv"))
if obs_files:
    obs = pd.concat([pd.read_csv(p) for p in obs_files], ignore_index=True)
    if (obs["s5p_valid_days"] > obs["days"]).mean() > 0.01:
        print("WARNING: s5p_valid_days exceeds days-in-month for >1% of cell-months. The S5P L3 collection "
              "holds one image per ORBIT, so this export counted orbits, not days. Re-run the observability "
              "export with the fixed gee_features.py before using the audit.")
    obs.to_csv(out.with_name("real_cell_month_obs.csv"), index=False)
    print(f"observability table: {len(obs)} cell-months -> {out.with_name('real_cell_month_obs.csv')}")
