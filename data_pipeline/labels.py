"""Weak labels: ONE definition shared by assemble.py and label_preview.py, so counts always agree.

  conflict_related   : an ACLED "Explosions/Remote violence" or "Battles" event with
                       geo_precision <= conflict_prec (default 1) lies within r_conflict km and +/- dt_conflict
                       days of the alert, and the alert is not a static source.
  static_or_artefact : FIRMS `type` says "other static land source" for the majority of detections.
  environmental_fire : FIRMS says "presumed vegetation fire" AND no ACLED conflict event
                       within r_clear km and +/- dt_clear days.
  otherwise          : unlabelled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_KM = 6371.0
CONFLICT_TYPES = {"Explosions/Remote violence", "Battles"}
NEED = {"event_type", "geo_precision", "event_date", "latitude", "longitude"}


def _from_ucdp_ged(ac: pd.DataFrame) -> pd.DataFrame:
    """Normalise a UCDP GED / Candidate Events export to the ACLED-style columns used below.
    Every GED row is a violent event, so all are treated as conflict events. Quality filters mirror the
    ACLED ones: location precision <= 2 (where_prec) and the exact day known (date_prec == 1)."""
    ac = ac.copy()
    if "country" in ac.columns:
        ac = ac[ac["country"].astype(str).str.contains("Ukraine", case=False)]
    n0 = len(ac)
    if "date_prec" in ac.columns:
        ac = ac[ac["date_prec"] == 1]
    print(f"UCDP GED: {n0} Ukraine events, {len(ac)} with exact date; "
          f"type_of_violence: {ac['type_of_violence'].value_counts().to_dict() if 'type_of_violence' in ac else 'n/a'}")
    return pd.DataFrame({"event_type": "Battles", "geo_precision": ac["where_prec"].values,
                         "event_date": ac["date_start"].values,
                         "latitude": ac["latitude"].values, "longitude": ac["longitude"].values})


def load_acled(path, max_prec: int = 2) -> pd.DataFrame:
    """Load the conflict-event file (ACLED event-level CSV, or UCDP GED CSV, auto-detected)."""
    ac = pd.read_csv(path, low_memory=False)
    if {"where_prec", "date_start", "type_of_violence"} <= set(ac.columns):
        ac = _from_ucdp_ged(ac)
    elif not NEED <= set(ac.columns):
        raise SystemExit(f"ACLED file is missing columns {sorted(NEED - set(ac.columns))}. "
                         f"Columns found: {list(ac.columns)}. Export event-level data with coordinates.")
    print("ACLED event types in file:", ac["event_type"].value_counts().to_dict())
    ac = ac[ac["event_type"].isin(CONFLICT_TYPES) & (ac["geo_precision"] <= max_prec)].copy()
    ac["day"] = pd.to_datetime(ac["event_date"], format="mixed").values.astype("datetime64[D]").astype(np.int64)
    return ac


def weak_labels(df: pd.DataFrame, ac: pd.DataFrame, r_conflict=5.0, dt_conflict=1, r_clear=25.0, dt_clear=3,
                conflict_prec=1):
    """Return (label int array: -1 unlabelled, 0 static, 1 environmental, 2 conflict; rule string array).

    Asymmetric precision: conflict POSITIVES need a precisely located event (geo_precision <= conflict_prec,
    default 1 = specific place), because a 5 km match is meaningless for events only located to ~25 km.
    The environmental EXCLUSION window uses ALL events (precision <= 2), so an alert is only called
    environmental when no event, precise or approximate, is plausibly nearby."""
    pts = np.radians(df[["lat", "lon"]].values)
    cday = pd.to_datetime(df["date"]).values.astype("datetime64[D]").astype(np.int64)

    def near(events, r_km, dt):
        tree = BallTree(np.radians(events[["latitude", "longitude"]].values), metric="haversine")
        days = events["day"].values
        hits = tree.query_radius(pts, r=r_km / EARTH_KM)
        return np.array([bool(len(h)) and bool((np.abs(days[h] - d) <= dt).any()) for h, d in zip(hits, cday)])

    precise = ac[ac["geo_precision"] <= conflict_prec]
    conflict_near = near(precise, r_conflict, dt_conflict)
    conflict_wide = near(ac, r_clear, dt_clear)
    nan_type = df["firms_type_veg_frac"].isna().mean()
    if nan_type > 0.2:
        print(f"WARNING: {nan_type:.0%} of alerts have no FIRMS type; missing type is treated as "
              f"'vegetation fire', which inflates the environmental class.")
    static = df["firms_type_static_frac"].fillna(0).to_numpy() >= 0.5
    veg = df["firms_type_veg_frac"].fillna(1).to_numpy() >= 0.5

    label = np.full(len(df), -1)
    label[veg & ~conflict_wide] = 1
    label[conflict_near & ~static] = 2
    label[static] = 0
    rule = np.select([static, conflict_near, veg & ~conflict_wide],
                     ["firms_static_type", f"acled_within_{r_conflict}km_{dt_conflict}d", "firms_veg_no_acled"],
                     "unlabelled")
    return label, rule
