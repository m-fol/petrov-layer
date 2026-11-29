"""What would another source buy? Counterfactual changes to the observability audit.

    python scripts/audit_counterfactual.py --out runs/audit_counterfactual

Uses only the cell-month observation table. All scenarios are assumptions about the sensor, stated in the output:
 * an additional independent, all-weather source that observes an event with probability p (for example tasked
   commercial SAR, or a ground source), added to capacity;
 * perfect optical, thermal or atmospheric visibility (the component set to 1), to show which component drives blindness;
 * the minimum p that brings the share of blind cell-months (capacity < 2) below 5% or 1%.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cap = capacity_table(pd.read_csv(ROOT / "data" / "real_cell_month_obs.csv"))
comps = ["p_thermal", "p_optical", "p_radar", "p_atmos"]
WORST = ["2022-11", "2023-04", "2023-12", "2024-02"]


def blind(c):
    return (c < 2).astype(float)


def row(name, c):
    d = cap.assign(c=c)
    by = d.groupby("month").c.apply(lambda x: (x < 2).mean())
    r = {"scenario": name, "blind_all": float((c < 2).mean())}
    r.update({m: float(by[m]) for m in WORST})
    r["months_over_half_blind"] = int((by > 0.5).sum())
    return r


rows = [row("Audit as measured", cap.capacity.values)]
for p in (0.3, 0.5, 0.8):
    rows.append(row(f"+ all-weather source, p={p}", cap.capacity.values + p))
for name, col in [("Perfect optical visibility", "p_optical"), ("Perfect thermal visibility", "p_thermal"),
                  ("Perfect atmospheric visibility", "p_atmos")]:
    c = cap.capacity.values - cap[col].values + 1.0
    rows.append(row(name, c))
rows.append(row("Perfect optical + thermal + atmos.", cap.capacity.values - cap[["p_optical", "p_thermal", "p_atmos"]].sum(1).values + 3.0))
res = pd.DataFrame(rows)
res.to_csv(out / "counterfactual.csv", index=False)
pd.set_option("display.width", 230)
print(res.round(3).to_string(index=False))

# minimum all-weather p needed so that at most 5% / 1% of cell-months stay blind
need = (2.0 - cap.capacity).clip(lower=0)
print("\nminimum p for an added independent all-weather source:")
for q in (0.95, 0.99):
    allp = float(need.quantile(q))
    bym = need.groupby(cap.month).quantile(q)
    print(f"  keeps <= {1 - q:.0%} of cell-months blind: p >= {allp:.2f} overall; worst months " +
          ", ".join(f"{m}: {bym[m]:.2f}" for m in WORST))

# what drives blindness: components in blind vs other cell-months
b = cap.capacity < 2
print("\nmean component value, blind vs other cell-months:")
print(pd.DataFrame({"blind": cap.loc[b, comps].mean(), "other": cap.loc[~b, comps].mean()}).round(3).to_string())
print("\nshare of blind cell-months whose lowest component is:")
print(cap.loc[b, comps].idxmin(axis=1).value_counts(normalize=True).round(3).to_string())
print("\nradar component saturated (=1) in", round(float((cap.p_radar >= 0.999).mean()), 3), "of cell-months")
