"""H5: escalation recall by audit capacity of the alert block-month, forward period (post-hoc reuse of runs/forward_diag scores).
    python scripts/forward_recall_capacity.py
"""
import sys, math
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table
cal = pd.read_csv(ROOT/"runs/forward_diag/scores_calibration.csv"); fw = pd.read_csv(ROOT/"runs/forward_diag/scores_forward.csv")
al = pd.read_csv(ROOT/"data/forward/real_alerts.csv", usecols=["cell_id","date","label"])
assert len(al) == len(fw)
al["month"] = al.date.str[:7]
cap = capacity_table(pd.read_csv(ROOT/"data/forward/real_cell_month_obs.csv"))
BLOCK = 8
for d in (cap, al):
    d["block_id"] = ((d.cell_id // 10000)//BLOCK)*1000 + ((d.cell_id % 10000)//BLOCK)
bm = cap.groupby(["block_id","month"]).capacity.mean().rename("capacity").reset_index()
al = al.merge(bm, on=["block_id","month"], how="left")
print("matched", al.capacity.notna().mean())
fw["capacity"] = al.capacity.values
def thr(df, col, alpha=0.05):
    s = np.sort(df.loc[df.y==0, col].values); k = math.ceil((len(s)+1)*(1-alpha)); return s[k-1]
rng = np.random.default_rng(0)
def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]; return np.percentile(b,[2.5,97.5])
for name, col in [("ungated p", "p"), ("first design s", "s_layer")]:
    t = thr(cal, col); fw["esc"] = fw[col] > t
    print(f"\n{name}: threshold {t:.3f}")
    for lab, m in [("capacity <2", fw.capacity<2), ("2-2.5", (fw.capacity>=2)&(fw.capacity<=2.5)), (">2.5", fw.capacity>2.5)]:
        c = fw[m & (fw.y==1)]; n = fw[m & (fw.y==0)]
        lo, hi = ci(c.esc.values.astype(float)) if len(c) else (np.nan,)*2
        print(f"  {lab}: conflict n={len(c)} recall {c.esc.mean():.3f} ({lo:.3f}-{hi:.3f}); non-conflict n={len(n)} FAR {n.esc.mean():.3f}")
