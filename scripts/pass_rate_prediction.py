"""Corroboration pass rates and the pre-registered floor prediction for the rule-gated first design. No model is trained.

    python scripts/pass_rate_prediction.py --train data/real_alerts_shape.csv --target data/south_fwd/real_alerts.csv --config configs/real.json --out runs/south_forward

For non-conflict alerts it prints the share passing the corroboration rule in the calibration fold (same inner split as transfer_south.py, fold 0)
and in the target, per quarter, and the floor prediction for the gated first design:

    floor = pass_target * alpha / pass_calibration

(if the score of passing alerts exceeded the gated threshold at the calibration rate alpha / pass_calibration). It is a floor, not a forecast:
it ignores any shift in the scores of the alerts that pass (in the main-area forward test the floor was 7.0% against 11.3% observed).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.data import load_table  # noqa: E402
from petrov.rules import corroboration  # noqa: E402
from petrov.schema import CONFLICT, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--alpha", type=float, default=0.05)
a = ap.parse_args()
cfg = json.load(open(a.config))
D, R = cfg["decision"], cfg["rules"]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

A = load_table(a.train).reset_index(drop=True)
B = load_table(a.target).reset_index(drop=True)
for d in (A, B):
    d["is_con"] = (d["label"] == CONFLICT).astype(int)
g = A.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
g["neg"] = g.n - g.c
g = g.sort_values("n", ascending=False)
tc, tn = g.c.sum() / 5, g.neg.sum() / 5
load, fold_of = np.zeros((5, 2)), {}
for b, c, ng in zip(g.block_id, g.c, g.neg):
    j = int(np.argmin(load[:, 0] / tc + load[:, 1] / tn))
    fold_of[b] = j
    load[j] += (c, ng)
A["inner"] = A.block_id.map(fold_of)
iv = A[A.inner == 0].reset_index(drop=True)


def passes(d):
    return corroboration(d, R)["n_corroborating"].to_numpy() >= D["min_corroboration"]


iv_neg = iv[iv.is_con == 0]
pc = passes(iv_neg).mean()
B["q"] = pd.to_datetime(B["date"]).dt.to_period("Q").astype(str)
Bn = B[B.is_con == 0].copy()
Bn["pass"] = passes(Bn)
pt = Bn["pass"].mean()
floor = pt * a.alpha / pc
print(f"calibration fold: {len(iv_neg)} non-conflict alerts, corroboration pass rate {pc:.3f}")
print(f"target: {len(Bn)} non-conflict alerts, pass rate {pt:.3f}")
print(f"floor for the gated first design FAR at alpha {a.alpha}: {floor:.3f}   (direction: {'above' if pt > pc else 'at or below'} the target)")
q = Bn.groupby("q")["pass"].agg(["mean", "size"]).reset_index().rename(columns={"mean": "pass_rate", "size": "n"})
print(q.round(3).to_string(index=False))
q.to_csv(out / "pass_rate_by_quarter.csv", index=False)
pd.DataFrame([{"pass_calibration": pc, "pass_target": pt, "floor": floor, "alpha": a.alpha}]).to_csv(out / "pass_rate_summary.csv", index=False)
