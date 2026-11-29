"""Shared data schema for the Petrov Layer.

One row = one *candidate alert*: a (grid cell, day) on which a satellite
thermal-anomaly product reported at least one detection. The layer's job is
to decide what that alert most plausibly is, how sure it can be, and whether
the conditions of observation even allowed a confident answer.

Both the synthetic generator and the real-data pipeline emit exactly these
columns, so everything downstream is identical for both.
"""

CLASSES = ["static_or_artefact", "environmental_fire", "conflict_related"]
CONFLICT = 2

# Features grouped by *independent evidence source* (modality).
# Thermal/optical/radar/atmos are independent sensors that can corroborate
# each other. Weather and context are not corroborating evidence: they are
# the background against which a signal is interpreted (confounders).
MODALITIES = {
    "thermal": [
        "viirs_count",          # VIIRS 375 m detections in cell-day
        "viirs_frp_sum",        # summed fire radiative power (MW)
        "viirs_frp_max",
        "viirs_night_frac",     # fraction of detections at night
        "viirs_conf_high_frac", # fraction flagged high confidence
        "viirs_persist_30d",    # fraction of previous 30 days with detections (static sources recur)
        "modis_count",          # MODIS 1 km detections (second thermal instrument)
    ],
    "optical": [
        "s2_dnbr",              # Sentinel-2 differenced Normalised Burn Ratio (pre - post)
        "s2_dndvi",             # NDVI drop
    ],
    "radar": [
        "s1_dvv",               # Sentinel-1 VV backscatter change (dB)
        "s1_dvh",               # VH backscatter change (dB)
    ],
    "atmos": [
        "s5p_co_anom",          # Sentinel-5P CO column anomaly (z-score)
    ],
    "weather": [
        "t2m_max",              # ERA5-Land daily max temperature (deg C)
        "rh_min",               # minimum relative humidity (%)
        "wind_max",             # max 10 m wind (m/s)
        "precip_7d",            # 7-day accumulated precipitation (mm)
        "soil_moisture",        # top-layer volumetric soil water (m3/m3)
        "fwi_proxy",            # 0-1 fire-weather proxy derived from the above
    ],
    "context": [
        "cropland_frac",        # ESA WorldCover fractions in the cell
        "forest_frac",
        "built_frac",
        "doy_sin",
        "doy_cos",
    ],
}

# Independent sensors that can corroborate an alert.
SENSOR_MODALITIES = ["thermal", "optical", "radar", "atmos"]
# Always-present background modalities (reanalysis / static maps).
BACKGROUND_MODALITIES = ["weather", "context"]

# Observation-condition metadata: not evidence about the event itself,
# but about whether the event *could* have been seen.
OBSERVABILITY = [
    "s2_cloud_frac",        # cloud fraction of the best Sentinel-2 scene
    "s2_days_since_clear",  # days between event and nearest clear S2 scene
    "s1_days_since_obs",    # days between event and nearest S1 acquisition
    "viirs_overpasses",     # number of VIIRS overpasses that day
]

ID_COLS = ["alert_id", "cell_id", "date", "lat", "lon", "block_id"]
LABEL = "label"


# Optional thermal-shape features (real-data pipeline only). All are causal: same day or earlier.
THERMAL_SHAPE = [
    "viirs_spread_km",      # rms spread of same-day VIIRS detections inside the cell (km)
    "viirs_frp_mean",       # mean fire radiative power per detection (MW)
    "viirs_prev3_count",    # VIIRS detections in the cell over the previous 3 days
    "viirs_run_days",       # consecutive days with detections, ending on the alert day
    "viirs_nbr_cells",      # of the 8 neighbouring cells, how many also have detections that day
]


def enable_thermal_shape():
    """Add THERMAL_SHAPE to the thermal modality IN PLACE (so every module that imported MODALITIES or
    ALL_FEATURES sees it). Call once, before building any model, when the data table carries these columns."""
    for c in THERMAL_SHAPE:
        if c not in MODALITIES["thermal"]:
            MODALITIES["thermal"].append(c)
    ALL_FEATURES[:] = [f for m in MODALITIES for f in MODALITIES[m]]


def avail_col(modality: str) -> str:
    return f"avail_{modality}"


AVAIL_COLS = [avail_col(m) for m in SENSOR_MODALITIES]
ALL_FEATURES = [f for m in MODALITIES for f in MODALITIES[m]]

# Data products each modality is derived from (written into evidence records).
SOURCES = {
    "thermal": ["NASA FIRMS VIIRS_SNPP_SP / VIIRS_NOAA20_SP (375 m)", "NASA FIRMS MODIS_SP (1 km)"],
    "optical": ["COPERNICUS/S2_SR_HARMONIZED", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"],
    "radar": ["COPERNICUS/S1_GRD (IW, VV+VH)"],
    "atmos": ["COPERNICUS/S5P/OFFL/L3_CO"],
    "weather": ["ECMWF/ERA5_LAND/DAILY_AGGR"],
    "context": ["ESA/WorldCover/v200"],
}
