"""Observability audit: where and when could the system have seen anything?

Input: a cell x month table of how many usable observations each sensor
produced (synthetic generator, or the GEE export in data_pipeline/).
Output: per cell-month "corroboration capacity" = number of independent
sensors with at least one usable observation, plus summary statistics.

The point for the paper: absence of a detection is only evidence of absence
where capacity was high. Everywhere else the map is silent because the
sensors were, not because the ground was.
"""
from __future__ import annotations

import pandas as pd


def capacity_table(obs: pd.DataFrame, s1_expected_per_month=5):
    """Expected number of independent sensors able to observe an event on a random day.

    Each sensor contributes the probability that a usable observation exists
    near the event: share of S2 acquisitions that were clear, share of nights
    VIIRS had a clear view, share of days with a valid S5P retrieval, share of
    expected S1 acquisitions that actually happened. Summing gives an expected
    corroboration capacity in [0, 4]. Monthly *counts* would hide this: one
    clear scene in a month says little about the other 29 days.
    """
    t = obs.copy()
    t["p_optical"] = (t["s2_clear_obs"] / t["s2_acquisitions"].clip(lower=1)).clip(0, 1)
    t["p_radar"] = (t["s1_obs"] / s1_expected_per_month).clip(0, 1)
    t["p_thermal"] = (t["viirs_clear_nights"] / t["days"]).clip(0, 1)
    t["p_atmos"] = (t["s5p_valid_days"] / t["days"]).clip(0, 1)
    t["capacity"] = t[["p_thermal", "p_optical", "p_radar", "p_atmos"]].sum(1)
    t["can_optical"] = t["p_optical"] >= 0.5
    return t


def summarise(cap: pd.DataFrame) -> dict:
    by_month = cap.groupby("month")["capacity"].apply(lambda c: (c < 2).mean())
    by_cell = cap.groupby("cell_id")["capacity"].mean()
    return {
        "frac_cell_months_capacity_lt2": float((cap["capacity"] < 2).mean()),
        "frac_cell_months_no_optical": float((~cap["can_optical"]).mean()),
        "worst_month": str(by_month.idxmax()),
        "worst_month_frac_lt2": float(by_month.max()),
        "best_month_frac_lt2": float(by_month.min()),
        "cell_capacity_p10": float(by_cell.quantile(0.1)),
        "cell_capacity_p90": float(by_cell.quantile(0.9)),
    }
