"""How much local labelled data does a new area need to set the escalation threshold? (exploratory)

    python scripts/calibration_budget.py --records runs/detector_lean/records.pkl --out runs/calibration_budget

For each setting and each number of calibration blocks k (2, 4, 8, 16), repeatedly (300 draws) k blocks are drawn at random, the split-conformal threshold at alpha = 0.05 is set from their
non-conflict alerts, and the REMAINING blocks are scored: false-alarm rate and recall of the frozen lean detector (lean_gbt) and of the thermal-only baseline, mean and standard deviation over draws.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--records", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--reps", type=int, default=300)
a = ap.parse_args()
R = pd.read_pickle(a.records)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def conformal(neg, alpha=0.05):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


rows = []
for setting, r in R.items():
    block, y = r["block"], r["y"]
    ub = np.unique(block)
    for k in (2, 4, 8, 16):
        if k >= len(ub) - 3:
            continue
        acc = {m: dict(far=[], rec=[], ncal=[]) for m in ("lean_gbt", "thermal_only_lr")}
        for _ in range(a.reps):
            cb = rng.choice(ub, k, replace=False)
            cal = np.isin(block, cb)
            te = ~cal
            if (cal & ~y).sum() < 30 or (te & y).sum() < 5:
                continue
            for m in acc:
                s = r["s"][m]
                t = conformal(s[cal & ~y])
                e = s > t
                acc[m]["far"].append(e[te & ~y].mean())
                acc[m]["rec"].append(e[te & y].mean())
                acc[m]["ncal"].append(int((cal & ~y).sum()))
        for m, v in acc.items():
            rows.append(dict(setting=setting, k_blocks=k, model=m, draws=len(v["far"]), cal_negatives=np.mean(v["ncal"]), far_mean=np.mean(v["far"]), far_sd=np.std(v["far"]),
                             recall_mean=np.mean(v["rec"])))
res = pd.DataFrame(rows)
res.to_csv(out / "calibration_budget.csv", index=False)
pd.set_option("display.width", 250)
d = res[res.model == "lean_gbt"]
print(d.pivot(index="setting", columns="k_blocks", values="far_mean").round(3).to_string())
print(d.pivot(index="setting", columns="k_blocks", values="far_sd").round(3).to_string())
print(d.pivot(index="setting", columns="k_blocks", values="cal_negatives").round(0).to_string())
print(res.groupby(["model", "k_blocks"])[["far_mean", "far_sd", "recall_mean"]].mean().round(3).to_string())
