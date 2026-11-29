"""Post hoc descriptive check of the audit's 'capacity' (an expected number of sensors, not a probability of corroboration).

    python scripts/capacity_pn2.py

For every cell-month, the probability that at least two of the four sensors are available if their availabilities were independent
(Poisson-binomial), compared with the capacity index (sum of the four availabilities), and the correlation of the four availabilities across cell-months.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table  # noqa: E402

cap = capacity_table(pd.read_csv(ROOT / "data/real_cell_month_obs.csv"))
P = cap[["p_thermal", "p_optical", "p_radar", "p_atmos"]].to_numpy()


def pb(p):
    d = np.array([1.0])
    for x in p:
        d = np.convolve(d, [1 - x, x])
    return d


p2 = np.array([pb(r)[2:].sum() for r in P])
c = cap["capacity"].to_numpy()
print(f"{len(c)} cell-months; capacity < 2 in {(c < 2).mean():.3f}")
print(f"among them: mean P(at least two available | independence) = {p2[c < 2].mean():.2f}; share with P >= 0.5: {(p2[c < 2] >= 0.5).mean():.3f}")
print(f"capacity >= 2: mean P = {p2[c >= 2].mean():.2f}")
print(pd.DataFrame(P, columns=["thermal", "optical", "radar", "atmos"]).corr().round(2).to_string())
