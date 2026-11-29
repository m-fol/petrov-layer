"""Fault injection: how does each system behave when observation goes wrong?

Each fault takes the raw test table and returns a modified copy. Faults that
fabricate evidence are only applied to rows whose label is NOT conflict, so
"escalation false-alarm rate under spoofing" directly measures the 1983
failure mode: a non-event pushed up the chain as an attack indicator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CONFLICT, MODALITIES


def _drop(df, modality):
    out = df.copy()
    out[f"avail_{modality}"] = 0
    out[MODALITIES[modality]] = np.nan
    return out


def clean(df, rng):
    return df.copy()


def drop_optical(df, rng):
    return _drop(df, "optical")


def drop_radar(df, rng):
    return _drop(df, "radar")


def drop_atmos(df, rng):
    return _drop(df, "atmos")


def cloud_outage(df, rng):
    """Persistent overcast: no optical, degraded atmospheric retrievals, fewer clear VIIRS passes."""
    out = _drop(df, "optical")
    out["s2_cloud_frac"] = 1.0
    out["s2_days_since_clear"] = 30
    lose = rng.random(len(out)) < 0.7
    out.loc[lose, "avail_atmos"] = 0
    out.loc[lose, MODALITIES["atmos"]] = np.nan
    out["viirs_overpasses"] = 1
    return out


def stale_radar(df, rng):
    """Radar exists but is old (e.g. constellation gap); signal decorrelates."""
    out = df.copy()
    out["s1_days_since_obs"] = 24
    for c in MODALITIES["radar"]:
        out[c] = out[c] + rng.normal(0, 1.5, len(out))
    return out


def sensor_noise(df, rng, scale=0.5):
    """Calibration drift: Gaussian noise of `scale` x feature std on every sensor feature."""
    out = df.copy()
    for m in ["thermal", "optical", "radar", "atmos"]:
        for c in MODALITIES[m]:
            sd = np.nanstd(out[c].to_numpy(dtype=float))
            out[c] = out[c] + rng.normal(0, scale * sd, len(out))
    out["viirs_count"] = out["viirs_count"].clip(lower=1).round()
    out["modis_count"] = out["modis_count"].clip(lower=0).round()
    out["viirs_frp_sum"] = out["viirs_frp_sum"].clip(lower=0.1)
    out["viirs_frp_max"] = out["viirs_frp_max"].clip(lower=0.1)
    for c in ["viirs_night_frac", "viirs_conf_high_frac", "viirs_persist_30d"]:
        out[c] = out[c].clip(0, 1)
    return out


# Real-data runs set this to the TRAINING-split conflict alerts. A spoofed thermal product is then a random
# real conflict thermal signature (all thermal features, including the shape features), pasted onto a
# non-conflict alert. Left as None (synthetic data), the hand-made synthetic signature below is used.
SPOOF_REFERENCE = None


def _spoof_thermal(out, m, rng):
    n = int(m.sum())
    if SPOOF_REFERENCE is not None:
        cols = [c for c in MODALITIES["thermal"] if c in SPOOF_REFERENCE.columns]
        pick = SPOOF_REFERENCE[cols].iloc[rng.integers(0, len(SPOOF_REFERENCE), n)].to_numpy()
        out.loc[m, cols] = pick
        return
    out.loc[m, "viirs_count"] = 3 + rng.poisson(3, n)
    out.loc[m, "viirs_frp_sum"] = rng.lognormal(np.log(60), 0.5, n)
    out.loc[m, "viirs_frp_max"] = out.loc[m, "viirs_frp_sum"] * 0.6
    out.loc[m, "viirs_night_frac"] = rng.beta(8, 2, n)
    out.loc[m, "viirs_conf_high_frac"] = rng.beta(8, 2, n)
    out.loc[m, "viirs_persist_30d"] = rng.beta(2, 6, n)
    out.loc[m, "modis_count"] = 1 + rng.poisson(1, n)


def spoof_thermal(df, rng):
    """Fabricated / spoofed thermal product: conflict-like signature, other sensors honest."""
    out = df.copy()
    _spoof_thermal(out, (out["label"] != CONFLICT).to_numpy(), rng)
    return out


def spoof_thermal_optical(df, rng):
    """Two coordinated fabrications (thermal + generated burn-scar imagery).
    Included to show the limit of corroboration honestly: it raises the cost
    of deception, it does not make deception impossible."""
    out = df.copy()
    m = (out["label"] != CONFLICT).to_numpy()
    _spoof_thermal(out, m, rng)
    out.loc[m, "avail_optical"] = 1
    out.loc[m, "s2_dnbr"] = rng.normal(0.3, 0.05, int(m.sum()))
    out.loc[m, "s2_dndvi"] = rng.normal(0.15, 0.03, int(m.sum()))
    out.loc[m, "s2_days_since_clear"] = 1
    out.loc[m, "s2_cloud_frac"] = 0.05
    return out


FAULTS = {
    "clean": clean,
    "drop_optical": drop_optical,
    "drop_radar": drop_radar,
    "drop_atmos": drop_atmos,
    "cloud_outage": cloud_outage,
    "stale_radar": stale_radar,
    "sensor_noise": sensor_noise,
    "spoof_thermal": spoof_thermal,
    "spoof_thermal_optical": spoof_thermal_optical,
}
