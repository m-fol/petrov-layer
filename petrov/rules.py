"""Transparent, rule-based checks that sit around the learned model.

The learned model answers "what is this most likely to be?". These rules
answer questions a reviewer, an analyst or a court can check by hand:
  * Did an *independent* sensor also see a physical event? (corroboration)
  * Is there a known environmental explanation? (confounders)
  * Could the event have been seen at all? (observability)
The final status combines both, and only one status is ever escalated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATUSES = [
    "CORROBORATED_CONFLICT_INDICATOR",   # the only status passed on for escalation
    "UNCORROBORATED_CONFLICT_INDICATOR", # single-source: hold, request tasking
    "ENVIRONMENTAL_EXPLANATION_LIKELY",
    "LIKELY_STATIC_SOURCE_OR_ARTEFACT",
    "INSUFFICIENT_OBSERVABILITY",        # the system cannot know; say so
    "AMBIGUOUS",
]
ESCALATE = "CORROBORATED_CONFLICT_INDICATOR"


def _v(df, col):
    return df[col].to_numpy(dtype=float)


def corroboration(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    """Per-sensor verdict: 1 = saw a surface event, 0 = looked and saw none, -1 = did not look."""
    def verdict(avail, positive):
        return np.where(avail > 0, positive.astype(int), -1)
    out = pd.DataFrame(index=df.index)
    out["thermal"] = verdict(_v(df, "avail_thermal"),
                             (_v(df, "viirs_conf_high_frac") >= 0.5) | (_v(df, "viirs_count") >= 2)
                             | (_v(df, "modis_count") >= 1))
    out["optical"] = verdict(_v(df, "avail_optical"), np.nan_to_num(_v(df, "s2_dnbr")) > r["dnbr_thr"])
    out["radar"] = verdict(_v(df, "avail_radar"),
                           (np.abs(np.nan_to_num(_v(df, "s1_dvv"))) > r["dvv_thr"])
                           | (np.abs(np.nan_to_num(_v(df, "s1_dvh"))) > r["dvv_thr"]))
    out["atmos"] = verdict(_v(df, "avail_atmos"), np.nan_to_num(_v(df, "s5p_co_anom")) > r["co_thr"])
    out["n_corroborating"] = (out[["thermal", "optical", "radar", "atmos"]] == 1).sum(1)
    out["n_observed"] = (out[["thermal", "optical", "radar", "atmos"]] >= 0).sum(1)
    return out


def confounders(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    doy = (np.degrees(np.arctan2(_v(df, "doy_sin"), _v(df, "doy_cos"))) % 360) / 360 * 365.25
    burn_window = ((doy > 75) & (doy < 125)) | ((doy > 195) & (doy < 255))
    out = pd.DataFrame(index=df.index)
    out["high_fire_weather"] = _v(df, "fwi_proxy") > r["fwi_thr"]
    out["agricultural_burn_window"] = (_v(df, "cropland_frac") > 0.4) & burn_window
    out["recurrent_static_source"] = _v(df, "viirs_persist_30d") > r["persist_thr"]
    out["n_confounders"] = out.sum(1)
    return out


def observability_score(df: pd.DataFrame) -> np.ndarray:
    """0-1: how well the independent sensors could have observed this event."""
    th = _v(df, "avail_thermal") * np.minimum(1, _v(df, "viirs_overpasses") / 2)
    op = _v(df, "avail_optical") * np.exp(-_v(df, "s2_days_since_clear") / 10) * (1 - 0.5 * _v(df, "s2_cloud_frac"))
    ra = _v(df, "avail_radar") * np.exp(-_v(df, "s1_days_since_obs") / 12)
    at = _v(df, "avail_atmos")
    return np.clip(0.30 * th + 0.30 * op + 0.25 * ra + 0.15 * at, 0, 1)


def decide(probs, epistemic, corr: pd.DataFrame, conf: pd.DataFrame, obs_score, d: dict,
           use_corroboration=True, dependence=None, p_escalate=None):
    """Map model output + rule checks to one status per alert.

    `dependence` (N, n_sensors) from Ensemble.sensor_dependence: if hiding a
    single sensor would drop P(conflict) by more than `max_single_source_dependence`,
    the claim is treated as single-source and is not escalated.
    """
    p_art, p_env, p_con = probs[:, 0], probs[:, 1], probs[:, 2]
    p_esc = d["p_escalate"] if p_escalate is None else p_escalate
    n_corr = corr["n_corroborating"].to_numpy()
    status = np.full(len(probs), "AMBIGUOUS", dtype=object)
    status[p_art >= d["p_indicator"]] = "LIKELY_STATIC_SOURCE_OR_ARTEFACT"
    status[p_env >= d["p_indicator"]] = "ENVIRONMENTAL_EXPLANATION_LIKELY"
    indicator = p_con >= min(d["p_indicator"], p_esc)
    status[indicator] = "UNCORROBORATED_CONFLICT_INDICATOR"
    strong = (p_con >= p_esc)
    if use_corroboration:
        strong &= n_corr >= d["min_corroboration"]
    if dependence is not None:
        strong &= dependence.max(1) <= d["max_single_source_dependence"]
    status[strong] = ESCALATE
    blind = (obs_score < d["min_observability"]) | (epistemic > d["max_epistemic"])
    status[blind & (status != "LIKELY_STATIC_SOURCE_OR_ARTEFACT")] = "INSUFFICIENT_OBSERVABILITY"
    return status
