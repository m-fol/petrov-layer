"""Keep all conflict-related and static alerts and a random sample of the environmental ones, to limit the Earth Engine workload.

    python data_pipeline/subsample_environmental.py --candidates data/south_fwd/candidates_labelled.csv --out data/south_fwd/candidates_sub.csv --n-env 2500 --seed 0

The seed (0) and the sample size (2,500) were fixed in PREREGISTRATION_south_forward.md before this script was run.
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--candidates", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n-env", type=int, default=2500)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

d = pd.read_csv(a.candidates)
col = "label" if "label" in d.columns else [c for c in d.columns if "label" in c][0]
print("label column:", col, d[col].value_counts().to_dict())
env_vals = {"environmental_fire", 1}
is_env = d[col].isin(env_vals)
rng = np.random.default_rng(a.seed)
env_idx = np.flatnonzero(is_env.to_numpy())
keep_env = rng.choice(env_idx, size=min(a.n_env, len(env_idx)), replace=False)
keep = np.zeros(len(d), dtype=bool)
keep[~is_env.to_numpy()] = True
keep[keep_env] = True
out = d[keep]
out.to_csv(a.out, index=False)
print(f"kept {len(out)} of {len(d)}: {out[col].value_counts().to_dict()} -> {a.out}")
