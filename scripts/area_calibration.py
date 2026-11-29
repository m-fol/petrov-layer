"""Does calibrating the threshold INSIDE the area fix the transfer of the escalation threshold? (exploratory design step)

    python scripts/area_calibration.py --records runs/detector_lean/records.pkl

For each setting, repeatedly (200 random block splits) a share of the blocks (30%) is used to set the split-conformal threshold at alpha = 0.05 from its non-conflict alerts, and the
rest is scored: recall and false-alarm rate per model, averaged over the splits (with the standard deviation over splits). In the main-area cross-validation this is the same as a
local calibration set.
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--records", required=True)
ap.add_argument("--share", type=float, default=0.30)
ap.add_argument("--reps", type=int, default=200)
a = ap.parse_args()
R = pd.read_pickle(a.records)
rng = np.random.default_rng(0)


def conformal(neg, alpha=0.05):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


rows = []
for setting, r in R.items():
    block, y, S = r["block"], r["y"], r["s"]
    ub = np.unique(block)
    out = {m: dict(far=[], rec=[]) for m in S}
    for _ in range(a.reps):
        cal_b = set(rng.choice(ub, max(int(a.share * len(ub)), 2), replace=False))
        cal = np.isin(block, list(cal_b))
        te = ~cal
        if (cal & ~y).sum() < 50 or (te & y).sum() < 5:
            continue
        for m in S:
            t = conformal(S[m][cal & ~y])
            e = S[m] > t
            out[m]["far"].append(e[te & ~y].mean())
            out[m]["rec"].append(e[te & y].mean())
    for m in S:
        rows.append(dict(setting=setting, model=m, n=len(out[m]["far"]), far=np.mean(out[m]["far"]), far_sd=np.std(out[m]["far"]), recall=np.mean(out[m]["rec"]), recall_sd=np.std(out[m]["rec"])))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(res.pivot(index="setting", columns="model", values="far").round(3).to_string())
print(res.pivot(index="setting", columns="model", values="recall").round(3).to_string())
res.to_csv(a.records.replace("records.pkl", "area_calibration.csv"), index=False)
