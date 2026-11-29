"""Physically-motivated synthetic candidate alerts.

This is NOT a substitute for real data. It exists so that:
  1. the whole pipeline (training, calibration, fault injection, evidence
     records, figures) runs end to end before any data is downloaded;
  2. you have a controlled setting where the ground truth is known, which is
     useful for a sanity-check section of the paper ("does the layer behave as
     designed when we *know* the answer?").

Generative story (deliberately simple, every choice is a knob):
  * a 2-D grid of cells with smooth land-cover fields (cropland/forest/built)
    and a few static industrial heat sources;
  * a front line that drifts over two years; conflict-related fires are more
    likely near it;
  * agricultural burning peaks in spring and after harvest; wildfire risk
    follows a fire-weather proxy built from temperature, humidity, wind, rain;
  * cloud cover is seasonal and spatially uneven, so optical observability is
    unequal across the map (this is what the observability audit measures);
  * each class leaves a different, *overlapping* fingerprint on each sensor;
  * a fraction of labels is flipped to mimic weak, event-database labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CLASSES


def _smooth_field(rng, nx, ny, n_bumps=12, scale=6.0):
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    f = np.zeros((nx, ny))
    for _ in range(n_bumps):
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        s = rng.uniform(0.5, 1.5) * scale
        f += rng.normal() * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s**2))
    return f


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_alerts=24000, nx=40, ny=40, n_days=730, block_size=8,
             label_noise=0.06, seed=0, start="2022-03-01"):
    """Return (alerts_df, cell_month_obs_df)."""
    rng = np.random.default_rng(seed)
    n_cells = nx * ny
    cx, cy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cx, cy = cx.ravel(), cy.ravel()

    # --- land cover -----------------------------------------------------
    logits = np.stack([_smooth_field(rng, nx, ny).ravel() + 0.6,   # cropland
                       _smooth_field(rng, nx, ny).ravel(),         # forest
                       _smooth_field(rng, nx, ny).ravel() - 1.2,   # built
                       np.zeros(n_cells) - 0.3])                   # other
    lc = np.exp(logits) / np.exp(logits).sum(0)
    crop, forest, built = lc[0], lc[1], lc[2]
    static_src = rng.random(n_cells) < (0.01 + 0.15 * built)       # industrial heat
    cloud_bias = 0.15 * np.tanh(_smooth_field(rng, nx, ny, 6, 10).ravel())

    # --- time -------------------------------------------------------------
    dates = pd.date_range(start, periods=n_days, freq="D")
    doy = dates.dayofyear.values.astype(float)
    t = np.arange(n_days)

    # cell x day fields (n_cells, n_days)
    season = -np.cos(2 * np.pi * (doy - 15) / 365.25)              # -1 winter, +1 summer
    t2m = 10 + 14 * season[None, :] + rng.normal(0, 3, (n_cells, n_days)) - 0.05 * cy[:, None]
    precip7 = rng.gamma(1.2, 9 - 3 * season[None, :].clip(-1, 1), (n_cells, n_days))
    rh = np.clip(72 - 1.3 * (t2m - 10) + 0.4 * precip7 + rng.normal(0, 7, t2m.shape), 8, 100)
    wind = rng.gamma(2.0, 2.4, t2m.shape)
    soil = np.clip(0.34 - 0.004 * t2m + 0.002 * precip7 + rng.normal(0, 0.03, t2m.shape), 0.05, 0.5)
    fwi = _sigmoid((t2m - 20) / 5 + (40 - rh) / 15 + (wind - 5) / 4 - precip7 / 12 - (soil - 0.25) * 8)
    cloud_mean = np.clip(0.5 - 0.22 * season[None, :] + cloud_bias[:, None], 0.05, 0.95)

    burn_season = (np.exp(-((doy - 100) / 18) ** 2) + 1.2 * np.exp(-((doy - 225) / 20) ** 2))
    front_x = nx / 2 + 5 * np.sin(2 * np.pi * cy[:, None] / ny * 1.5) + 4 * (t[None, :] / n_days)
    front_k = np.exp(-np.abs(cx[:, None] - front_x) / 2.5)

    lam = np.stack([
        0.004 + 0.25 * static_src[:, None] * np.ones((1, n_days)),           # artefact / static
        0.08 * crop[:, None] * burn_season[None, :] + 0.10 * forest[:, None] * fwi ** 2,  # environmental
        0.12 * front_k * (0.6 + built[:, None]),                              # conflict
    ])
    tot = lam.sum(0).ravel()
    idx = rng.choice(tot.size, size=n_alerts, replace=False, p=tot / tot.sum())
    ci, di = np.unravel_index(idx, (n_cells, n_days))
    pc = lam[:, ci, di].T
    cum = np.cumsum(pc / pc.sum(1, keepdims=True), axis=1)
    y = (rng.random(n_alerts)[:, None] > cum).sum(1).clip(0, 2)

    # --- per-alert observation conditions ---------------------------------
    cl = np.clip(rng.beta(2, 2, n_alerts) * 0.6 + cloud_mean[ci, di] * 0.7 - 0.1, 0, 1)
    p_clear = np.clip(1 - cloud_mean[ci, di], 0.05, 0.95)
    s2_days = rng.integers(0, 3, n_alerts) + 5 * (rng.geometric(p_clear) - 1)
    s2_ok = s2_days <= 10
    s2_cloud = np.where(s2_ok, cl * 0.5, np.clip(cl + 0.3, 0, 1))
    s1_days = rng.integers(0, 4, n_alerts)
    s1_ok = rng.random(n_alerts) > 0.10                                    # acquisition gaps
    s1_days = np.where(s1_ok, s1_days, rng.integers(7, 25, n_alerts))
    s1_ok = s1_days <= 6
    s5_ok = rng.random(n_alerts) > (0.15 + 0.6 * cl)
    overpasses = rng.integers(2, 5, n_alerts)

    f = {k: np.zeros(n_alerts) for k in [
        "viirs_count", "viirs_frp_sum", "viirs_frp_max", "viirs_night_frac",
        "viirs_conf_high_frac", "viirs_persist_30d", "modis_count",
        "s2_dnbr", "s2_dndvi", "s1_dvv", "s1_dvh", "s5p_co_anom"]}
    fw = fwi[ci, di]
    b, cr, fo = built[ci], crop[ci], forest[ci]
    for k in range(3):
        m = y == k
        n = m.sum()
        if k == 0:
            cnt = 1 + rng.poisson(0.6, n)
            frp = rng.lognormal(np.log(4.5), 0.6, n) * cnt
            night = rng.beta(4, 4, n)
            conf = rng.beta(2, 5, n)
            pers = np.where(static_src[ci[m]], rng.beta(6, 2, n), rng.beta(1, 8, n))
            dnbr, dndvi = rng.normal(0, 0.04, n), rng.normal(0, 0.03, n)
            dvv, dvh = rng.normal(0, 0.7, n), rng.normal(0, 0.8, n)
        elif k == 1:
            cnt = 1 + rng.poisson(2 + 6 * fw[m])
            frp = rng.lognormal(np.log(8) + 1.2 * fw[m], 0.8) * cnt
            night = np.where(fo[m] > cr[m], rng.beta(2.5, 4, n), rng.beta(1.5, 6, n))
            conf = rng.beta(4, 3, n)
            pers = rng.beta(1.5, 6, n)
            dnbr = rng.normal(0.22 + 0.2 * fw[m], 0.1)
            dndvi = rng.normal(0.14, 0.06, n)
            dvv, dvh = rng.normal(-0.6, 0.8, n), rng.normal(-1.2, 0.9, n)
        else:
            cnt = 1 + rng.poisson(2.5, n)
            frp = rng.lognormal(np.log(12), 0.9, n) * cnt
            night = rng.beta(4, 3, n)
            conf = rng.beta(4, 2.5, n)
            pers = rng.beta(2.5, 5, n)
            dnbr, dndvi = rng.normal(0.12, 0.1, n), rng.normal(0.08, 0.06, n)
            dvv = rng.normal(0.4 + 1.8 * b[m], 1.0)
            dvh = rng.normal(-0.3 + 1.2 * b[m], 1.0)
        f["viirs_count"][m] = cnt
        f["viirs_frp_sum"][m] = frp
        f["viirs_frp_max"][m] = frp * np.where(cnt > 1, rng.beta(3, 2, n), 1.0)
        f["viirs_night_frac"][m] = night
        f["viirs_conf_high_frac"][m] = conf
        f["viirs_persist_30d"][m] = pers
        f["modis_count"][m] = rng.poisson(0.45 * cnt)
        f["s2_dnbr"][m], f["s2_dndvi"][m] = dnbr, dndvi
        f["s1_dvv"][m], f["s1_dvh"][m] = dvv, dvh

    # observation degradations: haze noise on optical, staleness on radar
    f["s2_dnbr"] += rng.normal(0, 0.1 * s2_cloud + 0.01 * s2_days)
    f["s1_dvv"] += rng.normal(0, 0.08 * s1_days)
    f["s1_dvh"] += rng.normal(0, 0.08 * s1_days)
    f["s5p_co_anom"] = 0.35 * np.log1p(f["viirs_frp_sum"]) - 1.0 + rng.normal(0, 0.8, n_alerts)

    # weak labels: flip a fraction to a random other class
    flip = rng.random(n_alerts) < label_noise
    y_obs = y.copy()
    y_obs[flip] = (y[flip] + rng.integers(1, 3, flip.sum())) % 3

    df = pd.DataFrame(f)
    for col, ok in [("s2_dnbr", s2_ok), ("s2_dndvi", s2_ok),
                    ("s1_dvv", s1_ok), ("s1_dvh", s1_ok), ("s5p_co_anom", s5_ok)]:
        df.loc[~ok, col] = np.nan
    df["avail_thermal"] = 1
    df["avail_optical"] = s2_ok.astype(int)
    df["avail_radar"] = s1_ok.astype(int)
    df["avail_atmos"] = s5_ok.astype(int)
    df["t2m_max"], df["rh_min"] = t2m[ci, di], rh[ci, di]
    df["wind_max"], df["precip_7d"] = wind[ci, di], precip7[ci, di]
    df["soil_moisture"], df["fwi_proxy"] = soil[ci, di], fw
    df["cropland_frac"], df["forest_frac"], df["built_frac"] = cr, fo, b
    d = doy[di]
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)
    df["s2_cloud_frac"], df["s2_days_since_clear"] = s2_cloud, s2_days
    df["s1_days_since_obs"], df["viirs_overpasses"] = s1_days, overpasses
    df["alert_id"] = [f"SYN-{i:06d}" for i in range(n_alerts)]
    df["cell_id"] = ci
    df["date"] = dates[di].strftime("%Y-%m-%d")
    df["lat"] = 48.0 + cy[ci] * 0.05            # placeholder coordinates
    df["lon"] = 35.0 + cx[ci] * 0.05
    df["block_id"] = (cx[ci] // block_size) * 1000 + (cy[ci] // block_size)
    df["label"] = y_obs
    df["label_true"] = y                         # only exists for synthetic data
    df["label_name"] = [CLASSES[k] for k in y_obs]

    # --- cell-month observability table (for the audit) -------------------
    months = pd.PeriodIndex(dates, freq="M")
    rows = []
    for mo in months.unique():
        dm = np.where(months == mo)[0]
        cm = cloud_mean[:, dm].mean(1)
        n_acq = max(1, len(dm) // 5)
        rows.append(pd.DataFrame({
            "cell_id": np.arange(n_cells), "month": str(mo),
            "lat": 48.0 + cy * 0.05, "lon": 35.0 + cx * 0.05,
            "days": len(dm),
            "s2_acquisitions": n_acq,
            "s2_clear_obs": rng.binomial(n_acq, 1 - cm),
            "s1_obs": rng.binomial(max(1, len(dm) // 6), 0.9),
            "viirs_clear_nights": rng.binomial(len(dm), 1 - cm),
            "s5p_valid_days": rng.binomial(len(dm), np.clip(0.85 - 0.6 * cm, 0, 1)),
        }))
    obs = pd.concat(rows, ignore_index=True)
    return df, obs
